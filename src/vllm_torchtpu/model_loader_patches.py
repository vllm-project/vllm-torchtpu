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
"""EP-sharded weight filtering for the Run:AI streamer and DefaultModelLoader.

vLLM's ``--enable-ep-weight-filter`` skips non-local expert tensors during
loading, but only in ``DefaultModelLoader`` (local files) and only for
tensor names ending in ``.weight``. Neither restriction works for TPU MoE
serving from object storage:

- ``RunaiModelStreamerLoader`` (the only ``gs://`` weight path) streams the
  FULL checkpoint into anonymous host memory on every rank. For a 1.5 TB
  MoE checkpoint at 8 ranks/host this exceeds host RAM long before the
  load finishes (Ray OOM kill at 95% of a 944 GB host).
- Compressed-tensors MXFP4 checkpoints name their expert weights
  ``.weight_packed`` / ``.weight_scale``, which the upstream filter never
  matches.

The Run:AI patch below teaches the Run:AI path to build its fetch plan from
the safetensors headers and REQUEST ONLY the byte ranges of tensors this
rank keeps: dense weights, plus the packed weights AND scales of its own
experts. Skipped tensors are never fetched from storage at all.

The DefaultModelLoader patch below fixes the matching gap in vLLM 0.27.0's
local-files path: ``should_skip_weight`` only matches names ending in
``.weight``, so for quantized MoE checkpoints it keeps every expert's
packed/scale tensors (such as ``.weight_packed``, ``.weight_scale``,
``.weight_scale_inv``, ``.weight_scale_2``, and ``.scale``). The patch
replaces the predicate with one whose suffix allowlist
(``_EXPERT_WEIGHT_SUFFIXES``) covers all of those per-expert suffixes.

Divergence from upstream noted: upstream deliberately keeps every expert's
scale tensors because some GPU backends reduce a global activation-scale
max across experts. The TPU compressed-tensors MoE methods consume scales
strictly per local expert (see ``compressed_tensors_moe/utils.py``), and at
896 experts the scales alone are ~85 GB per rank, so they are filtered
here like the packed weights. Per-expert activation ``.input_scale``
tensors (ModelOpt NVFP4, needed globally by FlashInfer backends) are not
in the allowlist and stay unfiltered.
"""

import contextlib
import dataclasses
import functools
import gc
import json
import logging
import os
import struct
import threading
import time
import typing
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.distributed.constants import default_pg_timeout

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.tpu_mp_multihost import local_tpu_worker_count
from vllm_torchtpu.logger import init_logger

if typing.TYPE_CHECKING:
    from vllm.config import LoadConfig, VllmConfig

logger = init_logger(__name__)

# Aggregate host memory budget across local TPU workers for Run:AI streaming
# buffers when neither memory_limit nor RUNAI_STREAMER_MEMORY_LIMIT is set.
# Shares a 40 GiB per-host budget across local ranks instead of letting each
# rank allocate runai-model-streamer's 40 GB default
# (DEFAULT_MEMORY_LIMIT_STRING), floored at the largest checkpoint tensor at
# load time so large-tensor checkpoints still load.
# TODO(https://github.com/dsx-ai-factory/model-streamer/issues/389): Remove
# once runai-model-streamer bounds non-distributed multi-rank loads to a
# node-shared limit by default, matching rank_memory_limit().
_RUNAI_HOST_MEMORY_BUDGET_BYTES = 40 << 30
_RUNAI_STREAMER_LOAD_FORMATS = ("runai_streamer", "runai_streamer_sharded")
# Key in VllmConfig.additional_config (listed in
# runner.utils.HASH_IGNORED_ADDITIONAL_CONFIG_KEYS) carrying the automatic
# per-rank cap from check_and_update_config to the load-time FileStreamer patch.
TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY = "tpu_auto_runai_memory_limit"


def _default_runai_memory_limit(local_ranks: int) -> int:
    return _RUNAI_HOST_MEMORY_BUDGET_BYTES // local_ranks


def _is_runai_load_without_memory_limit(load_config: "LoadConfig") -> bool:
    """Whether this is a Run:AI streamer load whose operator set no memory limit."""
    if load_config.load_format not in _RUNAI_STREAMER_LOAD_FORMATS:
        return False
    if envs.RUNAI_STREAMER_MEMORY_LIMIT is not None:
        return False
    extra_config = load_config.model_loader_extra_config
    return not (isinstance(extra_config, dict) and "memory_limit" in extra_config)


def apply_default_runai_streamer_memory_limit(vllm_config: "VllmConfig") -> None:
    """Record a default per-rank Run:AI streamer cap when multiple ranks share a host.

    Must run after executor backend selection in ``TpuPlatform.check_and_update_config``
    so ``parallel_config.use_ray`` reflects the resolved TPU executor. Stores the
    default in ``vllm_config.additional_config`` (ignored by config hashing) rather
    than ``load_config.model_loader_extra_config`` so the cap is only applied by
    the load-time ``FileStreamer`` wrapper together with its largest-tensor floor.
    """
    load_config = vllm_config.load_config
    if not _is_runai_load_without_memory_limit(load_config):
        return
    additional_config = vllm_config.additional_config
    if (
        not isinstance(additional_config, dict)
        or TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY in additional_config
    ):
        return
    parallel_config = vllm_config.parallel_config
    if parallel_config.use_ray:
        # Under Ray, ParallelConfig.nnodes stays 1 and does not reflect per-host
        # worker count. RayDistributedExecutorV2 exports LOCAL_WORLD_SIZE into
        # each worker, where the FileStreamer wrapper derives the cap at load time.
        return
    local_ranks = local_tpu_worker_count(parallel_config)
    if local_ranks <= 1:
        return
    memory_limit = _default_runai_memory_limit(local_ranks)
    vllm_config.additional_config = {
        **additional_config,
        TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY: memory_limit,
    }
    logger.info_once(
        "Defaulting %s memory_limit to %d bytes (%.2f GiB) per "
        "rank across %d local TPU ranks (override via "
        "--model-loader-extra-config '{\"memory_limit\": ...}' or "
        "RUNAI_STREAMER_MEMORY_LIMIT).",
        load_config.load_format,
        memory_limit,
        memory_limit / (1 << 30),
        local_ranks,
    )


# Suffixes of per-expert tensors that are safe to skip for non-local
# experts. Anything else (dense, shared experts, gate, norms, and NVFP4
# ``.input_scale`` scalars needed for global activation-scale reductions) is
# fetched by every rank. ``.scale`` is DeepSeek-V4's per-expert block scale
# (``ffn.experts.<e>.w1.scale``), 47 GiB across all 384 experts;
# ``.weight_scale_inv`` is block-scaled FP8's per-expert inverse scale; and
# ``.weight_scale_2`` is ModelOpt NVFP4's per-expert global weight scale.
_EXPERT_WEIGHT_SUFFIXES = (
    ".weight",
    ".weight_packed",
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_scale_2",
    ".scale",
)

# Set to ``source.is_unused_weight`` while ``DefaultModelLoader._get_weights_iterator``
# runs, so ``_should_skip_weight_tpu`` skips those tensors before ``get_tensor``.
_unused_weight_predicate: Callable[[str], bool] | None = None


def _should_skip(name: str, local_expert_ids: set[int]) -> bool:
    from vllm.model_executor.model_loader.ep_weight_filter import parse_expert_id

    from vllm_torchtpu.layers.adapter import expert_placement

    expert_id = parse_expert_id(name)
    if expert_id is None:
        return False
    if not name.endswith(_EXPERT_WEIGHT_SUFFIXES):
        return False
    if expert_placement.has_applied_layers():
        # The placement's rank list for this tensor's layer, at the EP rank the
        # layer's expert map was built for -- so the fetch and the expert map
        # agree by construction, whatever derived that rank.
        placed = expert_placement.fetch_filter_ids(name)
        if placed is not None:
            return expert_id not in placed
    return expert_id not in local_expert_ids


def _should_skip_weight_tpu(
    weight_name: str, local_expert_ids: set[int] | None
) -> bool:
    """Drop-in replacement for vLLM's ``should_skip_weight``.

    Same contract as upstream (``local_expert_ids=None`` means no
    filtering), but the suffix allowlist (``_EXPERT_WEIGHT_SUFFIXES``) also
    covers ``.weight_packed``, ``.weight_scale``, ``.weight_scale_inv``,
    ``.weight_scale_2``, and ``.scale``, so non-local experts are skipped
    before their bytes are read. Also skips weights marked unused by the
    loading model's ``is_unused_checkpoint_weight``.
    """
    if _unused_weight_predicate is not None and _unused_weight_predicate(weight_name):
        # Unused by the loading model (e.g. MTP draft). Used tensors still
        # go through the EP check below.
        return True
    if local_expert_ids is None:
        return False
    # EP weight filter: non-local expert.
    return _should_skip(weight_name, local_expert_ids)


def _compute_local_expert_ids(model_config=None) -> set[int] | None:
    """Local expert ids for this rank, or None when filtering is off.

    Mirrors ``DefaultModelLoader._init_ep_weight_filter`` (vLLM 0.26) so the
    fetch-time filter and the FusedMoE expert map agree by construction.
    """
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.model_loader import default_loader

    vllm_config = get_current_vllm_config()
    if model_config is None:
        model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config

    if not (
        model_config.is_moe
        and parallel_config.enable_expert_parallel
        and parallel_config.enable_ep_weight_filter
    ):
        return None
    # EPLB redundant slots may need foreign logical experts; do not filter.
    if parallel_config.enable_eplb:
        return None
    num_experts = model_config.get_num_experts()
    if num_experts <= 0:
        return None

    from vllm.distributed import (
        get_dp_group,
        get_pcp_group,
        get_tensor_model_parallel_rank,
    )

    from vllm_torchtpu import utils

    dp_size = parallel_config.data_parallel_size
    tp_size = parallel_config.tensor_parallel_size
    pcp_size = parallel_config.prefill_context_parallel_size
    dp_rank = get_dp_group().rank_in_group if dp_size > 1 else 0
    tp_rank = get_tensor_model_parallel_rank() if tp_size > 1 else 0
    pcp_rank = get_pcp_group().rank_in_group if pcp_size > 1 else 0
    ep_size = dp_size * pcp_size * tp_size
    ep_rank = utils.ep_rank(
        dp_rank=dp_rank,
        pcp_rank=pcp_rank,
        pcp_size=pcp_size,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )

    # Use the loader's symbol instead of importing the base helper directly.
    # Hierarchical EP replaces this symbol with its chip-aware ownership map,
    # and the streaming path must fetch the same replicated expert set.
    local_ids = default_loader.compute_local_expert_ids(
        num_experts,
        ep_size,
        ep_rank,
        placement=parallel_config.expert_placement_strategy,
    )
    if local_ids is not None:
        logger.info(
            "[sharded-ep-load] ep_size=%d ep_rank=%d placement=%s: "
            "this rank keeps %d/%d experts",
            ep_size,
            ep_rank,
            parallel_config.expert_placement_strategy,
            len(local_ids),
            num_experts,
        )
    return local_ids


class _OnlineFp8LayerFinisher:
    """Quantizes each decoder layer after all its checkpoint tensors are consumed."""

    def __init__(self, model: torch.nn.Module, names: list[str]) -> None:
        from vllm_torchtpu.layers.adapter.quantization.fp8 import (
            VllmFp8LinearMethodTPU,
        )

        # Checkpoint names keyed as the loader reads them, valued as the
        # module paths they land in.
        mapper = getattr(model, "hf_to_vllm_mapper", None)
        targets: dict[str, str] = {}
        for name in names:
            mapped = [name] if mapper is None else mapper.apply_list([name])
            if mapped:
                targets[name] = mapped[0]
        self._layers: dict[
            str, list[tuple[torch.nn.Module, VllmFp8LinearMethodTPU]]
        ] = {}
        self._pending: dict[str, set[str]] = {}
        self._owners: dict[str, str] = {}
        for prefix, module in model.named_modules():
            if not prefix.rsplit(".", 1)[-1].isdigit():
                continue
            selected = []
            for child in module.modules():
                method = getattr(child, "quant_method", None)
                if isinstance(method, VllmFp8LinearMethodTPU) and method.online_fp8:
                    selected.append((child, method))
            if not selected:
                continue
            expected = {
                name
                for name, target in targets.items()
                if target.startswith(prefix + ".")
            }
            if not expected:
                continue
            self._layers[prefix] = selected
            self._pending[prefix] = expected
            self._owners.update((name, prefix) for name in expected)

    def consumed(self, name: str) -> None:
        prefix = self._owners.pop(name, None)
        if prefix is None:
            return
        pending = self._pending[prefix]
        pending.remove(name)
        if pending:
            return
        for layer, method in self._layers.pop(prefix):
            method.process_weights_after_loading(layer)
        del self._pending[prefix]
        logger.info("[sharded-ep-load] completed online FP8 for %s", prefix)


def _sharded_runai_weights_iterator(
    hf_weights_files: list[str],
    local_expert_ids: set[int],
    use_tqdm_on_load: bool,
    model: torch.nn.Module | None = None,
    is_unused_weight: Callable[[str], bool] | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stream only this rank's tensors from the safetensors files.

    Reads each file's safetensors header (via the Run:AI streamer, so
    ``gs://`` and local paths both work), drops non-local expert tensors
    (and any checkpoint weights rejected by ``is_unused_weight``)
    from the request plan, and streams the surviving byte ranges as
    contiguous runs. The skipped bytes are never requested from storage.
    With ``model``, each decoder layer's online-FP8 linears are quantized
    as soon as the layer's tensors have been delivered.
    """
    import runai_model_streamer.safetensors_streamer.safetensors_pytorch as sp
    from runai_model_streamer.file_streamer import FileChunks
    from runai_model_streamer.safetensors_streamer.safetensors_streamer import (
        SafetensorsStreamer,
    )
    from tqdm.auto import tqdm
    from vllm.model_executor.model_loader.weight_utils import enable_tqdm

    with SafetensorsStreamer() as streamer:
        fs = streamer.file_streamer
        metas = sp.SafetensorsMetadata.from_files(fs, hf_weights_files, None)

        # Requests are indexed by their position: FileChunks.id == list index,
        # and tensors_by_request[id] lists the metadata of that run's chunks
        # in order.
        requests: list[FileChunks] = []
        tensors_by_request: list[list] = []
        # Kept tensors that occupy zero bytes never enter the fetch plan: the
        # streamer's request iterator silently drops a zero-byte chunk group
        # (and a zero-byte group at the head of its queue aborts the whole
        # remaining stream). They are yielded directly as empty tensors.
        zero_size_tensors: list = []
        kept = skipped = 0
        kept_bytes = skipped_bytes = 0

        run_start: int | None = None
        run_sizes: list[int] = []
        run_tensors: list = []

        def _flush(path: str) -> None:
            nonlocal run_start, run_sizes, run_tensors
            if run_sizes:
                # run_start is set whenever a size is appended to run_sizes.
                assert run_start is not None
                requests.append(
                    FileChunks.contiguous(len(requests), path, run_start, run_sizes)
                )
                tensors_by_request.append(run_tensors)
            run_start, run_sizes, run_tensors = None, [], []

        for path, meta in zip(hf_weights_files, metas):
            pos = meta.offset
            for tensor_meta, size in zip(meta.tensors_metadata, meta.read_sizes):
                if _should_skip(tensor_meta.name, local_expert_ids) or (
                    is_unused_weight is not None and is_unused_weight(tensor_meta.name)
                ):
                    skipped += 1
                    skipped_bytes += size
                    # A zero-byte skip leaves the byte stream contiguous, so
                    # the current run may continue through it.
                    if size:
                        _flush(path)
                elif size == 0:
                    kept += 1
                    zero_size_tensors.append(tensor_meta)
                else:
                    kept += 1
                    kept_bytes += size
                    if run_start is None:
                        run_start = pos
                    run_sizes.append(size)
                    run_tensors.append(tensor_meta)
                pos += size
            _flush(path)

        logger.info(
            "[sharded-ep-load] fetching %d tensors (%.1f GB) in %d ranges; "
            "skipping %d non-local expert tensors (%.1f GB) before fetch",
            kept,
            kept_bytes / 1e9,
            len(requests),
            skipped,
            skipped_bytes / 1e9,
        )

        finisher = None
        if model is not None:
            names = [t.name for group in tensors_by_request for t in group]
            names.extend(t.name for t in zero_size_tensors)
            finisher = _OnlineFp8LayerFinisher(model, names)

        fs.stream_files(requests, credentials=None, device="cpu", is_distributed=False)

        # Under torch-tpu's deferred eager mode, weight_loader's device
        # copies queue up and keep their HOST source tensors referenced
        # until the graph flushes. Left alone, every kept tensor's host
        # clone stays resident for the whole load (~all dense bytes per
        # rank; the pod died at 8 ranks x ~110 GB within 2 minutes of
        # streaming). This iterator runs on the same thread that consumes
        # the tensors, so a periodic device sync here releases the queued
        # copies' host sources and bounds resident memory to a window.
        sync_every = envs.TPU_SHARDED_LOAD_SYNC_EVERY

        def _device_sync() -> None:
            try:
                torch.accelerator.synchronize()
            except Exception:
                logger.warning_once(
                    "[sharded-ep-load] torch.accelerator.synchronize() unavailable "
                    "during load; host memory may accumulate."
                )

        progress = tqdm(
            total=kept,
            desc="Loading safetensors (EP-sharded Run:AI)",
            disable=not enable_tqdm(use_tqdm_on_load),
            mininterval=2,
        )
        try:
            for tensor_meta in zero_size_tensors:
                # create_torch_tensor returns torch.empty for zero-element
                # metadata without touching the buffer.
                yield (
                    tensor_meta.name,
                    sp.create_torch_tensor(memoryview(b""), tensor_meta),
                )
                if finisher is not None:
                    finisher.consumed(tensor_meta.name)
                progress.update(1)
            for yielded, (request_id, chunk_index, buffer) in enumerate(
                fs.get_chunks(), start=1
            ):
                tensor_meta = tensors_by_request[request_id][chunk_index]
                yield (
                    tensor_meta.name,
                    sp.create_torch_tensor(buffer, tensor_meta).clone(),
                )
                if finisher is not None:
                    finisher.consumed(tensor_meta.name)
                progress.update(1)
                if sync_every and yielded % sync_every == 0:
                    _device_sync()
        finally:
            progress.close()
        if sync_every:
            _device_sync()


def _patch_runai_local_rank_discovery() -> None:
    """Reuse the exported host-rank count instead of rediscovering it.

    Every ``SafetensorsStreamer`` instance runs
    ``_distributedStreamerParams.find_local_ranks``, which opens a process
    group over the whole world and all-gathers hostnames, so a load that
    only some ranks perform (the last pipeline stage loading its MTP draft)
    waits on the absent ranks until the store timeout. The first load in a
    process exports RUNAI_STREAMER_PROCESS_GROUP_SIZE from its discovery;
    later streamers read it back and skip the collective.
    """
    try:
        from runai_model_streamer.distributed_streamer import (
            distributed_streamer as rds,
        )

        params_cls = rds._distributedStreamerParams
    except (ImportError, AttributeError):
        logger.info_once(
            "[sharded-ep-load] runai streamer without host-rank discovery; "
            "nothing to patch."
        )
        return
    if getattr(params_cls, "_tpu_discovery_patch", False):
        return
    original_find_local_ranks = params_cls.find_local_ranks

    def find_local_ranks(self):
        size = os.environ.get("RUNAI_STREAMER_PROCESS_GROUP_SIZE")
        if size is None or not torch.distributed.is_initialized():
            return original_find_local_ranks(self)
        return int(size), torch.distributed.get_rank(), []

    params_cls.find_local_ranks = find_local_ranks
    params_cls._tpu_discovery_patch = True


def _resolve_auto_runai_memory_limit(vllm_config: "VllmConfig") -> int | None:
    """Return the automatic per-rank memory limit for ``vllm_config``, or ``None``.

    Returns ``None`` when the operator supplied ``memory_limit`` or
    ``RUNAI_STREAMER_MEMORY_LIMIT``, when the load format is not a Run:AI
    streamer loader, or when only one TPU rank loads on the host.
    """
    load_config = vllm_config.load_config
    if not _is_runai_load_without_memory_limit(load_config):
        return None
    additional_config = vllm_config.additional_config
    if (
        isinstance(additional_config, dict)
        and TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY in additional_config
    ):
        return int(additional_config[TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY])

    parallel_config = vllm_config.parallel_config
    if not parallel_config.use_ray:
        return None

    raw_local_world = os.environ.get("LOCAL_WORLD_SIZE", "")
    if not raw_local_world:
        return None
    from vllm_torchtpu import utils

    job_ranks = parallel_config.world_size * utils.get_dp_size(parallel_config)
    local_ranks = min(int(raw_local_world), job_ranks)
    if local_ranks <= 1:
        return None
    ray_limit = _default_runai_memory_limit(local_ranks)
    logger.info_once(
        "Defaulting %s memory_limit to %d bytes (%.2f GiB) per "
        "rank across %d local Ray TPU ranks (override via "
        "--model-loader-extra-config '{\"memory_limit\": ...}' or "
        "RUNAI_STREAMER_MEMORY_LIMIT).",
        load_config.load_format,
        ray_limit,
        ray_limit / (1 << 30),
        local_ranks,
    )
    return ray_limit


def patch_runai_file_streamer_memory_limit() -> None:
    """Apply and floor the automatic per-rank memory limit at the largest tensor.

    Wraps ``FileStreamer.stream_files``, which every Run:AI load reaches
    (``runai_streamer`` with or without the EP weight filter, and
    ``runai_streamer_sharded``).

    ``runai-model-streamer`` raises ``RunaiStreamerMemoryLimitException`` when
    a positive ``memory_limit`` is smaller than the largest chunk in the
    stream. Applying the automatic default (and flooring it at the largest
    tensor in ``file_stream_requests``) here lets large-tensor checkpoints keep
    loading without overriding an explicit operator limit or any caller that
    supplies a non-``None`` ``memory_limit`` (such as ``rank_memory_limit()``
    on an NCCL distributed path).
    """
    try:
        from runai_model_streamer.file_streamer import file_streamer as rfs

        file_streamer_cls = rfs.FileStreamer
    except (ImportError, AttributeError):
        logger.info_once(
            "[runai-memory-limit] runai_model_streamer without FileStreamer; "
            "nothing to patch."
        )
        return
    if getattr(file_streamer_cls, "_tpu_memory_limit_patch", False):
        return
    original_stream_files = file_streamer_cls.stream_files

    @functools.wraps(original_stream_files)
    def stream_files(
        self,
        file_stream_requests,
        credentials=None,
        device="cpu",
        memory_limit=None,
        *args,
        **kwargs,
    ):
        if memory_limit is None:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            auto_limit = (
                _resolve_auto_runai_memory_limit(vllm_config)
                if vllm_config is not None
                else None
            )
            if auto_limit is not None:
                largest_chunk = max(
                    (fc.max_chunk_size() for fc in file_stream_requests if fc.sizes),
                    default=0,
                )
                effective_limit = max(auto_limit, largest_chunk)
                if effective_limit > auto_limit:
                    logger.info_once(
                        "Raising automatic runai_streamer memory_limit from %d "
                        "bytes (%.2f GiB) to %d bytes (%.2f GiB) to fit the "
                        "largest checkpoint tensor.",
                        auto_limit,
                        auto_limit / (1 << 30),
                        effective_limit,
                        effective_limit / (1 << 30),
                    )
                memory_limit = effective_limit
        return original_stream_files(
            self,
            file_stream_requests,
            credentials,
            device,
            memory_limit,
            *args,
            **kwargs,
        )

    file_streamer_cls.stream_files = stream_files
    file_streamer_cls._tpu_memory_limit_patch = True


def patch_runai_sharded_expert_streaming() -> None:
    """Make ``RunaiModelStreamerLoader`` fetch only this rank's tensors.

    Inert unless ``--enable-expert-parallel`` AND
    ``--enable-ep-weight-filter`` are both set (and EPLB is off); any
    failure to set up the filter falls back to the stock full-checkpoint
    streaming.
    """
    from vllm.model_executor.model_loader import runai_streamer_loader as rsl

    if getattr(rsl.RunaiModelStreamerLoader, "_tpu_sharded_ep_patch", False):
        return
    _patch_runai_local_rank_discovery()
    original_get_iterator = rsl.RunaiModelStreamerLoader._get_weights_iterator
    original_load_weights = rsl.RunaiModelStreamerLoader.load_weights

    def load_weights(self, model, model_config):
        self._loading_model = model
        self._loading_model_config = model_config
        try:
            return original_load_weights(self, model, model_config)
        finally:
            self._loading_model = None
            self._loading_model_config = None

    def _get_weights_iterator(
        self,
        model_or_path: str,
        revision: str | None,
        is_unused_weight: Callable[[str], bool] | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        try:
            local_expert_ids = _compute_local_expert_ids(self._loading_model_config)
        except AttributeError:
            # A vLLM without the EP weight filter (no
            # enable_ep_weight_filter / expert_placement_strategy fields).
            logger.info_once(
                "[sharded-ep-load] this vLLM has no EP weight filter; "
                "using stock full-checkpoint streaming."
            )
            local_expert_ids = None
        except Exception:
            logger.exception(
                "[sharded-ep-load] filter setup failed; falling back to "
                "full-checkpoint streaming"
            )
            local_expert_ids = None
        if local_expert_ids is None:
            return original_get_iterator(
                self, model_or_path, revision, is_unused_weight
            )
        if getattr(self, "_is_distributed", False):
            # Per-rank fetch plans differ, so the streamer's cross-rank
            # broadcast mode would corrupt the chunk-id maps. Sharded
            # streaming already de-duplicates the heavy reads per rank.
            logger.info_once(
                "[sharded-ep-load] ignoring model_loader_extra_config "
                "'distributed': incompatible with per-rank sharded fetch "
                "plans; streaming per rank instead."
            )
        # The sharded iterator reads every shard header and skips unused
        # tensors itself, so a shard of only unused tensors costs no fetch.
        hf_weights_files = self._prepare_weights(model_or_path, revision)
        return _sharded_runai_weights_iterator(
            hf_weights_files,
            local_expert_ids,
            self.load_config.use_tqdm_on_load,
            self._loading_model,
            is_unused_weight=is_unused_weight,
        )

    rsl.RunaiModelStreamerLoader._loading_model = None
    # Default class attr for direct _get_weights_iterator calls.
    rsl.RunaiModelStreamerLoader._loading_model_config = None
    rsl.RunaiModelStreamerLoader.load_weights = load_weights
    rsl.RunaiModelStreamerLoader._get_weights_iterator = _get_weights_iterator
    rsl.RunaiModelStreamerLoader._tpu_sharded_ep_patch = True
    logger.info(
        "Applied TPU patch: EP-sharded Run:AI weight streaming "
        "(fetch only local experts when the EP weight filter is on)."
    )


def patch_default_loader_ep_weight_filter() -> None:
    """Widen ``DefaultModelLoader``'s EP weight filter to ``_EXPERT_WEIGHT_SUFFIXES``.

    vLLM 0.27.0's ``should_skip_weight`` only skips names ending in
    ``.weight``; quantized MoE checkpoints store per-expert packed weights
    and scales under ``.weight_packed``, ``.weight_scale``,
    ``.weight_scale_inv``, ``.weight_scale_2``, or ``.scale``, so the stock
    filter reads every expert's tensors on every rank. ``weight_utils``
    imports the predicate by value, so both module references are replaced.
    Inert when the EP weight filter is off: ``safetensors_weights_iterator``
    then passes ``local_expert_ids=None`` and the predicate keeps everything.

    The same predicate also skips tensors the loading model marks unused
    (``model.is_unused_checkpoint_weight``, e.g. an MTP draft's main-model
    weights). Upstream only uses that hook to drop whole shards and reads
    every tensor of the shards it keeps. ``safetensors_weights_iterator``
    does not take the hook, so ``_get_weights_iterator`` is wrapped to hold
    it in ``_unused_weight_predicate`` while its iterator runs.
    """
    from vllm.model_executor.model_loader import (
        default_loader,
        ep_weight_filter,
        weight_utils,
    )

    if getattr(weight_utils, "_tpu_ep_filter_patch", False):
        return
    weight_utils.should_skip_weight = _should_skip_weight_tpu
    ep_weight_filter.should_skip_weight = _should_skip_weight_tpu

    # With the filter on, upstream's "prefetch" strategy still reads whole
    # files: rank r reads sorted_files[r::world_size] in full, every expert
    # included. Under EP across hosts that pulls the other hosts' experts into
    # this host's page cache, while the files another host's ranks prefetched
    # are read here through mmap page faults. Prefetch only the byte ranges of
    # the tensors this rank keeps instead, across every file.
    original_iterator = weight_utils.safetensors_weights_iterator

    @functools.wraps(original_iterator)
    def safetensors_weights_iterator(
        hf_weights_files,
        use_tqdm_on_load,
        safetensors_load_strategy=None,
        local_expert_ids=None,
        **kwargs,
    ):
        if safetensors_load_strategy == "prefetch" and local_expert_ids is not None:
            _start_ep_range_prefetch(
                sorted(hf_weights_files, key=weight_utils._natural_sort_key),
                local_expert_ids,
                # The loading model's unused-tensor test, read now: the
                # iterator resets it when the load ends, and the prefetch
                # computes its ranges in the background.
                _unused_weight_predicate,
                kwargs.get(
                    "safetensors_prefetch_num_threads",
                    weight_utils.DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
                ),
                kwargs.get(
                    "safetensors_prefetch_block_size",
                    weight_utils.DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
                ),
            )
            safetensors_load_strategy = "lazy"
        elif safetensors_load_strategy is None and _unused_weight_predicate is not None:
            # Auto mode prefetches whole files on NFS/Lustre, unused tensors
            # included. Lazy reads only the tensors that are not skipped.
            safetensors_load_strategy = "lazy"
        return original_iterator(
            hf_weights_files,
            use_tqdm_on_load,
            safetensors_load_strategy,
            local_expert_ids,
            **kwargs,
        )

    original_get_weights_iterator = (
        default_loader.DefaultModelLoader._get_weights_iterator
    )

    @functools.wraps(original_get_weights_iterator)
    def _get_weights_iterator(self, source):
        is_unused = source.is_unused_weight
        if is_unused is None:
            return original_get_weights_iterator(self, source)

        def _iter_skipping_unused():
            global _unused_weight_predicate
            prev = _unused_weight_predicate
            _unused_weight_predicate = is_unused
            try:
                yield from original_get_weights_iterator(self, source)
            finally:
                _unused_weight_predicate = prev

        return _iter_skipping_unused()

    weight_utils.safetensors_weights_iterator = safetensors_weights_iterator
    default_loader.safetensors_weights_iterator = safetensors_weights_iterator
    default_loader.DefaultModelLoader._get_weights_iterator = _get_weights_iterator
    weight_utils._tpu_ep_filter_patch = True
    logger.info(
        "Applied TPU patch: EP weight filter covers %s, skips unused "
        "checkpoint tensors before read, and prefetch reads only local "
        "tensors (DefaultModelLoader).",
        "/".join(_EXPERT_WEIGHT_SUFFIXES),
    )


def _local_tensor_ranges(
    path: str,
    local_expert_ids: set[int],
    is_unused: Callable[[str], bool] | None = None,
) -> list[tuple[int, int]]:
    """Merged [start, end) file offsets of the tensors this rank keeps.

    Skips what the lazy iterator skips (``_should_skip_weight_tpu``): the
    loading model's unused tensors and the other ranks' experts.
    """
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    base = 8 + header_len
    spans = sorted(
        (base + v["data_offsets"][0], base + v["data_offsets"][1])
        for name, v in header.items()
        if name != "__metadata__"
        and not (is_unused is not None and is_unused(name))
        and not _should_skip(name, local_expert_ids)
    )
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _start_ep_range_prefetch(
    sorted_files: list[str],
    local_expert_ids: set[int],
    is_unused: Callable[[str], bool] | None,
    num_threads: int,
    block_size: int,
) -> None:
    """Read this rank's tensors into the page cache in a background thread.

    Reads go in the iterator's file order, so the lazy safetensors iterator
    that follows finds its pages cached. Dense tensors are kept by every rank;
    ranks on one host share those pages.
    """
    logger.info(
        "[ep-prefetch] started: %d files, %d local experts, num_threads=%d, "
        "block_size=%d bytes",
        len(sorted_files),
        len(local_expert_ids),
        num_threads,
        block_size,
    )
    _start_prefetch(
        sorted_files,
        lambda path: _local_tensor_ranges(path, local_expert_ids, is_unused),
        num_threads,
        block_size,
        "ep-prefetch",
    )


def _stoppable_prefetch_defaults() -> tuple[int, int]:
    """Upstream's prefetch defaults (num_threads, block_size).

    Imported at call time: ``vllm.config.load`` resolves vLLM's platform, and
    the TPU platform module imports this module, so a module-level import
    here would close an import cycle.
    """
    from vllm.config.load import (
        DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
        DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
    )

    return (
        DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
        DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
    )


def _prefetch_all_checkpoints_stoppable(
    sorted_files: list[str],
    num_prefetch_threads: int | None = None,
    block_size: int | None = None,
) -> None:
    """Stoppable stand-in for upstream's ``_prefetch_all_checkpoints``.

    Replaces that ``weight_utils`` internal while TPU_EVICT_WEIGHTS_PAGE_CACHE
    is on (``_install_stoppable_checkpoint_prefetch``), with its contract:
    this rank reads its share of the files, ``sorted_files[rank::world_size]``,
    whole into the page cache in a background thread. Unlike upstream's, the
    thread is registered, so it is stopped before the eviction.

    TODO(vllm-project/vllm#70945): drop this copy once upstream's prefetch
    thread can be stopped. The argument checks and the file split per rank
    are copied from vLLM v0.33.0 ``weight_utils._prefetch_all_checkpoints``,
    whose thread has no handle
    (``threading.Thread(target=_run_prefetch, daemon=True).start()``).
    Unset arguments take upstream's defaults (``_stoppable_prefetch_defaults``).
    """
    if num_prefetch_threads is None or block_size is None:
        default_threads, default_block = _stoppable_prefetch_defaults()
        if num_prefetch_threads is None:
            num_prefetch_threads = default_threads
        if block_size is None:
            block_size = default_block
    if num_prefetch_threads < 1:
        raise ValueError("safetensors prefetch num threads must be >= 1")
    if block_size < 1:
        raise ValueError("safetensors prefetch block size must be >= 1")
    if torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        rank = 0
        world_size = 1
    paths = sorted_files[rank::world_size]
    logger.info(
        "[checkpoint-prefetch] started: %d of %d files, num_threads=%d, "
        "block_size=%d bytes",
        len(paths),
        len(sorted_files),
        num_prefetch_threads,
        block_size,
    )
    _start_prefetch(
        paths,
        lambda path: [(0, os.path.getsize(path))],
        num_prefetch_threads,
        block_size,
        "checkpoint-prefetch",
    )


def _start_prefetch(
    sorted_files: list[str],
    file_ranges: Callable[[str], list[tuple[int, int]]],
    num_threads: int,
    block_size: int,
    label: str,
) -> None:
    """Read ``file_ranges(path)`` of each file into the page cache in a thread.

    Reads go in file order, in ``block_size`` chunks over ``num_threads``
    threads. The thread can outlive the load it serves, so it is registered:
    ``_stop_prefetch`` stops it once the runner has loaded every
    model, before any page cache eviction, so it cannot read evicted pages
    back in.
    """
    stop = threading.Event()

    def read(job: tuple[int, int, int]) -> int:
        if stop.is_set():
            return 0
        fd, off, size = job
        return len(os.pread(fd, size, off))

    def run() -> None:
        start = time.perf_counter()
        fds: list[int] = []
        jobs: list[tuple[int, int, int]] = []
        try:
            for path in sorted_files:
                if stop.is_set():
                    break
                try:
                    ranges = file_ranges(path)
                    fd = os.open(path, os.O_RDONLY)
                except (OSError, ValueError, struct.error):
                    # Skip the file, as upstream's prefetch does; the load
                    # still reads it.
                    logger.warning("[%s] skipped %s", label, path, exc_info=True)
                    continue
                fds.append(fd)
                for lo, hi in ranges:
                    jobs.extend(
                        (fd, off, min(block_size, hi - off))
                        for off in range(lo, hi, block_size)
                    )
            total = 0
            if not stop.is_set():
                with ThreadPoolExecutor(max_workers=num_threads) as executor:
                    total = sum(executor.map(read, jobs))
            elapsed = time.perf_counter() - start
            if stop.is_set():
                logger.info(
                    "[%s] stopped after %.1f GiB from %d files in %.1f s",
                    label,
                    total / 2**30,
                    len(sorted_files),
                    elapsed,
                )
            else:
                logger.info(
                    "[%s] read %.1f GiB from %d files in %.1f s (%.2f GiB/s)",
                    label,
                    total / 2**30,
                    len(sorted_files),
                    elapsed,
                    total / 2**30 / max(elapsed, 1e-9),
                )
        except Exception:
            logger.warning("[%s] prefetch failed", label, exc_info=True)
        finally:
            for fd in fds:
                os.close(fd)

    thread = threading.Thread(target=run, name=label, daemon=True)
    with _prefetch_lock:
        # Drop the threads that ended. Started under the lock, so every
        # registered thread is alive until it ends, and a concurrent stop
        # never joins one that has not started.
        _prefetches[:] = [(t, e) for t, e in _prefetches if t.is_alive()]
        _prefetches.append((thread, stop))
        thread.start()


# Prefetch threads started by _start_prefetch that may still be running.
_prefetches: list[tuple[threading.Thread, threading.Event]] = []
_prefetch_lock = threading.Lock()


def _stop_prefetch() -> None:
    """Stop this process's prefetch threads and wait for them to exit.

    Every registered thread: the EP range prefetch and the stoppable
    whole-file prefetch. Reads already issued finish; queued ones are skipped.
    """
    with _prefetch_lock:
        prefetches = list(_prefetches)
        _prefetches.clear()
    for _, stop in prefetches:
        stop.set()
    for thread, _ in prefetches:
        thread.join()


def _evict_one_checkpoint_file(fpath: str, log_level: int) -> float | None:
    if not os.path.isfile(fpath):
        return None
    try:
        file_size_gb = os.path.getsize(fpath) / (1024**3)
        with open(fpath, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        logger.log(
            log_level,
            "[tpu-model-loader] Evicted %s (%.2f GB) from host page cache.",
            fpath,
            file_size_gb,
        )
        return file_size_gb
    except Exception as e:
        logger.warning(
            "[tpu-model-loader] Failed to evict page cache for %s: %s",
            fpath,
            e,
        )
        return None


def _evict_checkpoint_page_cache(files: list[str]) -> None:
    """Drop clean host page cache for weight files via posix_fadvise.

    Every rank evicts, but only the first rank of each host logs at INFO: the
    page cache, and so the result, is the host's.
    """
    from vllm.distributed.parallel_state import is_local_first_rank

    if not files:
        return
    log_level = logging.INFO if is_local_first_rank() else logging.DEBUG
    max_workers = min(len(files), os.cpu_count() or 32)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        sizes = list(
            executor.map(
                functools.partial(_evict_one_checkpoint_file, log_level=log_level),
                files,
            )
        )
    evicted_count = sum(s is not None for s in sizes)
    evicted_gb = sum(s for s in sizes if s is not None)
    gc.collect()
    logger.log(
        log_level,
        "[tpu-model-loader] Evicted %d weight files (%.2f GB) from host page cache.",
        evicted_count,
        evicted_gb,
    )


@dataclasses.dataclass(frozen=True)
class _DraftShardFilterContext:
    shared_keys: tuple[str, ...] = ()
    speculative_method: str | None = None


_draft_load_tls = threading.local()


def _current_draft_load_context() -> _DraftShardFilterContext | None:
    stack = getattr(_draft_load_tls, "stack", None)
    return stack[-1] if stack else None


@contextlib.contextmanager
def draft_weight_load_context(
    shared_keys: tuple[str, ...] = (),
    speculative_method: str | None = None,
):
    """Propagates draft weight-sharing context to model loader shard filters."""
    stack = getattr(_draft_load_tls, "stack", None)
    if stack is None:
        stack = []
        _draft_load_tls.stack = stack
    stack.append(
        _DraftShardFilterContext(
            shared_keys=tuple(shared_keys),
            speculative_method=speculative_method,
        )
    )
    try:
        yield
    finally:
        stack.pop()


def _read_safetensors_index_weight_map(
    candidates: list[str],
    index_file: str,
) -> dict[str, str] | None:
    """Loads ``weight_map`` from the first readable safetensors index file."""
    seen: set[str] = set()
    for folder in candidates:
        if not folder:
            continue
        index_path = os.path.join(folder, index_file)
        if index_path in seen:
            continue
        seen.add(index_path)
        try:
            if os.path.isfile(index_path):
                with open(index_path, encoding="utf-8") as f:
                    data = json.load(f)
                weight_map = data.get("weight_map") if isinstance(data, dict) else None
                if isinstance(weight_map, dict):
                    return weight_map
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning_once(
                "Draft indexed shard filter: failed reading %s (%s); "
                "falling back to all shards.",
                index_path,
                exc,
            )
    return None


def _is_draft_checkpoint_key(
    key: str,
    *,
    shared_keys: tuple[str, ...],
    keep_embed: bool,
    keep_lm_head: bool,
) -> bool:
    if shared_keys and any(sk in key for sk in shared_keys):
        return False
    if key.startswith(("mtp.", "model.mtp.")):
        return True
    if keep_embed and "embed_tokens" in key:
        return True
    return bool(keep_lm_head and "lm_head" in key)


def _filter_draft_safetensors_files(
    hf_weights_files: list[str],
    *,
    hf_folder: str | None,
    index_file: str,
    model_or_path: str,
    model: typing.Any = None,
) -> list[str]:
    """Filters ``hf_weights_files`` to shards containing draft tensors."""
    if len(hf_weights_files) <= 1:
        return hf_weights_files

    first_dir = os.path.dirname(hf_weights_files[0]) if hf_weights_files else ""
    candidates = [c for c in (hf_folder, first_dir, model_or_path) if c]
    weight_map = _read_safetensors_index_weight_map(candidates, index_file)
    if not weight_map:
        logger.warning_once(
            "Draft indexed shard filter: index %s not found under %s; "
            "falling back to all %d shards.",
            index_file,
            candidates,
            len(hf_weights_files),
        )
        return hf_weights_files

    if not any(k.startswith(("mtp.", "model.mtp.")) for k in weight_map):
        logger.warning_once(
            "Draft indexed shard filter: no mtp.* keys in %s; "
            "falling back to all %d shards.",
            index_file,
            len(hf_weights_files),
        )
        return hf_weights_files

    ctx = _current_draft_load_context()
    shared_keys = ctx.shared_keys if ctx is not None else ()
    keep_embed = getattr(model, "has_own_embed_tokens", True) and not any(
        "embed_tokens" in sk for sk in shared_keys
    )
    keep_lm_head = getattr(model, "has_own_lm_head", True) and not any(
        "lm_head" in sk for sk in shared_keys
    )

    wanted_files = {
        wf
        for k, wf in weight_map.items()
        if _is_draft_checkpoint_key(
            k,
            shared_keys=shared_keys,
            keep_embed=keep_embed,
            keep_lm_head=keep_lm_head,
        )
    }
    if not wanted_files:
        return hf_weights_files

    wanted_basenames = {os.path.basename(wf) for wf in wanted_files}
    kept: list[str] = []
    for path in hf_weights_files:
        rel = os.path.relpath(path, hf_folder) if hf_folder else None
        if (
            (rel is not None and rel in wanted_files)
            or path in wanted_files
            or os.path.basename(path) in wanted_basenames
        ):
            kept.append(path)

    if not kept:
        logger.warning(
            "Draft indexed shard filter matched 0/%d files; "
            "falling back to all shards.",
            len(hf_weights_files),
        )
        return hf_weights_files

    if len(kept) < len(hf_weights_files):
        logger.info(
            "Draft indexed shard filter: loading %d/%d shards "
            "(skipped %d target-only shards).",
            len(kept),
            len(hf_weights_files),
            len(hf_weights_files) - len(kept),
        )
    return kept


def patch_draft_indexed_shard_loading() -> None:
    """Filter draft model loads to only shards referenced in safetensors index.

    Guarded dynamically by ``envs.VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS``.
    """
    from vllm.config import ModelConfig
    from vllm.model_executor.model_loader import default_loader as dl
    from vllm.model_executor.model_loader import runai_streamer_loader as rsl

    if not getattr(dl.DefaultModelLoader, "_tpu_draft_indexed_shard_patch", False):
        dl_orig_prepare = dl.DefaultModelLoader._prepare_weights
        dl_orig_load = typing.cast(
            Callable[..., None], dl.DefaultModelLoader.load_weights
        )

        def dl_load_weights(
            self, model: torch.nn.Module, model_config: ModelConfig
        ) -> None:
            prev = getattr(self, "_draft_shard_filter_state", None)
            self._draft_shard_filter_state = (model, model_config)
            try:
                return dl_orig_load(self, model, model_config)
            finally:
                self._draft_shard_filter_state = prev

        def dl_prepare_weights(self, *args, **kwargs):
            res = dl_orig_prepare(self, *args, **kwargs)
            if not envs.VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS:
                return res
            if not (isinstance(res, tuple) and len(res) == 4):
                return res
            hf_folder, hf_weights_files, use_safetensors, index_file = res
            if not use_safetensors or len(hf_weights_files) <= 1:
                return res
            state = getattr(self, "_draft_shard_filter_state", None)
            model, model_config = state if state is not None else (None, None)
            is_draft = (
                getattr(model_config, "runner_type", None) == "draft"
                if model_config is not None
                else _current_draft_load_context() is not None
            )
            if not is_draft:
                return res
            model_name_or_path = (
                args[0] if args else kwargs.get("model_name_or_path", "")
            )
            filtered = _filter_draft_safetensors_files(
                hf_weights_files,
                hf_folder=hf_folder,
                index_file=index_file,
                model_or_path=model_name_or_path,
                model=model,
            )
            return (hf_folder, filtered, use_safetensors, index_file)

        dl.DefaultModelLoader.load_weights = dl_load_weights
        dl.DefaultModelLoader._prepare_weights = dl_prepare_weights
        dl.DefaultModelLoader._tpu_draft_indexed_shard_patch = True

    if not getattr(
        rsl.RunaiModelStreamerLoader, "_tpu_draft_indexed_shard_patch", False
    ):
        rsl_orig_prepare = rsl.RunaiModelStreamerLoader._prepare_weights
        rsl_orig_load = typing.cast(
            Callable[..., None], rsl.RunaiModelStreamerLoader.load_weights
        )

        def rsl_load_weights(
            self, model: torch.nn.Module, model_config: ModelConfig
        ) -> None:
            prev = getattr(self, "_draft_shard_filter_state", None)
            self._draft_shard_filter_state = (model, model_config)
            try:
                return rsl_orig_load(self, model, model_config)
            finally:
                self._draft_shard_filter_state = prev

        def rsl_prepare_weights(self, *args, **kwargs):
            hf_weights_files = rsl_orig_prepare(self, *args, **kwargs)
            if (
                not envs.VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS
                or len(hf_weights_files) <= 1
            ):
                return hf_weights_files
            state = getattr(self, "_draft_shard_filter_state", None)
            model, model_config = state if state is not None else (None, None)
            is_draft = (
                getattr(model_config, "runner_type", None) == "draft"
                if model_config is not None
                else _current_draft_load_context() is not None
            )
            if not is_draft:
                return hf_weights_files
            model_or_path = args[0] if args else kwargs.get("model_or_path", "")
            local_model = getattr(model_config, "model", None)
            hf_folder = (
                local_model
                if isinstance(local_model, str) and os.path.isdir(local_model)
                else None
            )
            return _filter_draft_safetensors_files(
                hf_weights_files,
                hf_folder=hf_folder,
                index_file="model.safetensors.index.json",
                model_or_path=model_or_path,
                model=model,
            )

        rsl.RunaiModelStreamerLoader.load_weights = rsl_load_weights
        rsl.RunaiModelStreamerLoader._prepare_weights = rsl_prepare_weights
        rsl.RunaiModelStreamerLoader._tpu_draft_indexed_shard_patch = True


def patch_default_model_loader_page_cache() -> None:
    """Evict host page cache for weight files once loaded into TPU HBM.

    Reading large models from local disk leaves significant clean page cache
    in host memory. Evicting via posix_fadvise(DONTNEED) drops this
    once weights are loaded into TPU HBM, freeing host memory for runtime
    allocations such as large KV cache offloading.
    Guarded by TPU_EVICT_WEIGHTS_PAGE_CACHE (default: False).

    ``load_weights`` only records the files; the eviction itself runs from
    ``evict_loaded_weights_page_cache`` once the runner has loaded every
    model. A draft model that reads the same checkpoint (e.g. MTP) would
    otherwise re-read it from cold disk right after it was evicted. Upstream's
    whole-file prefetch is replaced with a stoppable one, so it cannot read
    the evicted pages back in.
    """
    if not envs.TPU_EVICT_WEIGHTS_PAGE_CACHE:
        return

    from vllm.config import ModelConfig
    from vllm.model_executor.model_loader import default_loader as dl

    if getattr(dl.DefaultModelLoader, "_tpu_cache_evict_patch", False):
        return

    original_prepare_weights = dl.DefaultModelLoader._prepare_weights
    original_load_weights = typing.cast(
        Callable[..., None], dl.DefaultModelLoader.load_weights
    )

    def _prepare_weights(self, *args, **kwargs):
        res = original_prepare_weights(self, *args, **kwargs)
        if isinstance(res, tuple) and len(res) >= 2:
            self._loaded_weight_files = res[1]
        return res

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        original_load_weights(self, model, model_config)
        if hasattr(self, "_loaded_weight_files"):
            _loaded_weight_files.update(dict.fromkeys(self._loaded_weight_files))

    dl.DefaultModelLoader._prepare_weights = _prepare_weights
    dl.DefaultModelLoader.load_weights = load_weights
    dl.DefaultModelLoader._tpu_cache_evict_patch = True
    logger.info(
        "Applied TPU patch: DefaultModelLoader page cache eviction on load completion."
    )
    _install_stoppable_checkpoint_prefetch()


# Upstream's ``weight_utils._prefetch_all_checkpoints``, kept once replaced.
_upstream_prefetch_all_checkpoints: Callable[..., None] | None = None


def _install_stoppable_checkpoint_prefetch() -> None:
    """Replace upstream's whole-file prefetch with a stoppable one.

    ``safetensors_weights_iterator`` calls ``_prefetch_all_checkpoints``
    through the ``weight_utils`` module global, for the "prefetch" strategy
    and for auto-prefetch on NFS/Lustre. Its thread would keep reading after
    the eviction. ``test_upstream_whole_file_prefetch_is_replaceable`` fails
    if the pinned vLLM renames it, changes its parameters or stops calling it
    through that global.
    """
    global _upstream_prefetch_all_checkpoints
    from vllm.model_executor.model_loader import weight_utils

    upstream = weight_utils._prefetch_all_checkpoints
    if upstream is _prefetch_all_checkpoints_stoppable:
        return
    _upstream_prefetch_all_checkpoints = upstream
    weight_utils._prefetch_all_checkpoints = _prefetch_all_checkpoints_stoppable
    logger.info(
        "Applied TPU patch: stoppable whole-file checkpoint prefetch "
        "(weight_utils._prefetch_all_checkpoints)."
    )


# Weight files loaded by DefaultModelLoader and not yet evicted, in load order.
_loaded_weight_files: dict[str, None] = {}


def _evict_on_every_rank() -> bool:
    """Whether TPU_EVICT_WEIGHTS_PAGE_CACHE is on for every rank of this engine.

    Each process reads the flag from its own environment, and on a multi-host
    engine each host starts its own process, so the ranks can disagree. Every
    rank calls this once it has loaded every model, with the flag on or off,
    and the ranks agree on the minimum: if a rank has it off, no rank evicts.

    The agreement is an all-reduce over the world group's CPU (gloo) group, so
    it also waits until every rank has finished loading, bounded by that
    group's timeout (``--cpu-distributed-timeout-seconds``; torch's default,
    30 minutes, when unset). If a rank failed or stalled before this point,
    every rank fails within about that time instead of hanging.
    """
    from vllm.distributed import parallel_state

    from vllm_torchtpu import utils

    enabled = int(envs.TPU_EVICT_WEIGHTS_PAGE_CACHE)
    try:
        group = parallel_state.get_world_group()
    except AssertionError:
        return bool(enabled)  # distributed state not initialized: one process
    if group.world_size <= 1:
        return bool(enabled)
    try:
        agreed = utils.min_over_group(enabled, group.cpu_group)
    except RuntimeError as e:
        timeout = group.cpu_timeout or default_pg_timeout
        raise RuntimeError(
            "Not every rank of this engine finished loading within "
            f"{timeout.total_seconds():.0f} s (the CPU group timeout): a rank "
            "failed or stalled during the load. Look for its error in the logs "
            "of every host; if the load is only slow, raise "
            "--cpu-distributed-timeout-seconds."
        ) from e
    if enabled and not agreed:
        logger.warning(
            "[tpu-model-loader] TPU_EVICT_WEIGHTS_PAGE_CACHE is on in this "
            "process but off on another rank of this engine, so no rank evicts "
            "the weight page cache. Set it on every host to evict."
        )
    return bool(agreed)


def evict_loaded_weights_page_cache() -> None:
    """Stop the prefetch, then evict the host page cache of the loaded files.

    Called by every rank's runner after the target and any draft model are
    loaded.

    The prefetch threads (``_start_prefetch``) serve no load after this
    point, so every rank stops its own first, with or without eviction.

    Then every rank agrees on TPU_EVICT_WEIGHTS_PAGE_CACHE (opt-in), which
    also waits for every other rank to finish loading, bounded by the CPU
    group's timeout (``_evict_on_every_rank``). The page cache is shared
    across a host's ranks, and a slower rank (or, under pipeline parallelism,
    a later stage's draft load) may still be reading the checkpoint. A rank
    that never arrives fails the load instead of hanging the others. If every
    rank has the flag on, each evicts; a second eviction of a file is cheap.
    """
    _stop_prefetch()
    if not _evict_on_every_rank():
        return
    if not _loaded_weight_files:
        return
    files = list(_loaded_weight_files)
    _loaded_weight_files.clear()
    try:
        _evict_checkpoint_page_cache(files)
    except Exception as e:
        logger.warning("[tpu-model-loader] Page cache eviction skipped: %s", e)


# Shards every expert of a parameter receives, keyed by the shard written.
_SHARDS_PER_EXPERT = {"w1": 2, "w3": 2, "w2": 1}


class ExpertWriteTracker:
    """Tells when every expert of a parameter has been written.

    A w13 parameter receives a ``w1`` and a ``w3`` shard per expert, a w2
    parameter one ``w2`` shard. The shard being written says which kind the
    parameter is, so the count of writes that completes it is known from
    the first one, whatever order the shards arrive in. Writes with any
    other shard id (a loader that copies all experts at once passes None)
    and experts the loader never writes leave the parameter incomplete.
    """

    def __init__(self) -> None:
        self._seen: dict[int, set[tuple[int, str]]] = {}

    def record(self, param: torch.Tensor, expert_id: int, shard_id: str) -> bool:
        shards = _SHARDS_PER_EXPERT.get(shard_id)
        if shards is None:
            return False
        seen = self._seen.setdefault(id(param), set())
        seen.add((expert_id, shard_id))
        complete = len(seen) == param.shape[0] * shards
        if complete:
            del self._seen[id(param)]
        return complete


# Host bytes per device upload of a staged parameter.
_UPLOAD_CHUNK_BYTES = 256 << 20
# Parameters staged at once before the oldest is written early.
_MAX_STAGED = 32


def _rss_gib() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30


class ExpertParamStager:
    """Host stand-ins for expert parameters while their experts stream in.

    Loaders write each expert into the stand-in; the device parameter gets
    one upload when its last expert lands, or at the end of loading for
    parameters the loader never completes. Stand-in buffers are reused
    across parameters of the same shape, so host memory stays at a few
    parameters' worth however the runtime tracks upload sources.
    """

    def __init__(self) -> None:
        self._staged: dict[int, tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self._pool: dict[tuple, list[torch.Tensor]] = {}
        self._tracker = ExpertWriteTracker()
        self.written_early: set[int] = set()
        self.flushed = 0

    def staging(self, param: torch.nn.Parameter) -> bool:
        """Whether writes to ``param`` still go through a stand-in.

        A parameter written early keeps its later experts on the direct
        device path, so the early write is never overwritten.
        """
        return id(param) not in self.written_early

    def host_param(self, param: torch.nn.Parameter) -> torch.Tensor:
        entry = self._staged.get(id(param))
        if entry is None:
            if len(self._staged) >= _MAX_STAGED:
                oldest = next(iter(self._staged.values()))[0]
                self.written_early.add(id(oldest))
                self.flush(oldest)
            key = (tuple(param.shape), param.dtype)
            free = self._pool.get(key)
            buffer = (
                free.pop()
                if free
                else torch.empty(param.shape, dtype=param.dtype, device="cpu")
            )
            # The stand-in keeps the parameter's class and attributes so the
            # loader's dispatch on them (is_transposed, quant flags) holds.
            host = torch.Tensor._make_subclass(type(param), buffer, False)
            host.__dict__.update(param.__dict__)
            entry = (param, host)
            self._staged[id(param)] = entry
        return entry[1]

    def written(self, param: torch.nn.Parameter, expert_id: int, shard_id: str) -> bool:
        """Note one expert write; flush the parameter if it is complete."""
        if not self._tracker.record(param, expert_id, shard_id):
            return False
        self.flush(param)
        return True

    def flush(self, param: torch.nn.Parameter) -> None:
        """Upload ``param``'s stand-in to the device in slices and join them.

        The slices bound the source copies the runtime keeps per upload. One
        concatenation joins them rather than slice writes into a
        preallocated parameter: on TPU an in-place slice write is a program
        that rewrites the whole parameter, once per slice.
        """
        entry = self._staged.pop(id(param), None)
        if entry is None:
            return
        param, host = entry
        device = param.data.device
        per_row = max(1, host[0].numel() * host.element_size())
        step = max(1, _UPLOAD_CHUNK_BYTES // per_row)
        chunks = [
            host[start : start + step].to(device)
            for start in range(0, host.shape[0], step)
        ]
        param.data = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        del chunks
        if device.type == "tpu":
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors([param.data], wait=True)
        self.flushed += 1
        buffer = torch.Tensor._make_subclass(torch.Tensor, host.data, False)
        self._pool.setdefault((tuple(host.shape), host.dtype), []).append(buffer)
        logger.debug(
            "Staged expert parameter %d written: shape=%s staged=%d "
            "pooled=%d rss=%.1f GiB",
            self.flushed,
            tuple(param.shape),
            len(self._staged),
            sum(len(v) for v in self._pool.values()),
            _rss_gib(),
        )

    def flush_all(self) -> None:
        for param, _ in list(self._staged.values()):
            self.flush(param)
        self._pool.clear()

    def __len__(self) -> int:
        return len(self._staged)


# Layer mappings built by the expert mapping cache, and how many of them
# were compared with a fresh build on their first cache hit.
_expert_mapping_cache_stats = {"built": 0, "verified": 0}


def expert_mapping_cache_stats() -> dict[str, int]:
    return dict(_expert_mapping_cache_stats)


class _IndexedExpertMapping(list):
    """Expert mapping list carrying its prebuilt ``_index_expert_mapping`` dict."""

    __slots__ = ("expert_index",)
    expert_index: dict[typing.Any, typing.Any]


def patch_expert_mapping_cache() -> None:
    """Build each expert layer's checkpoint mapping once, not once per call.

    ``RoutedExperts.load_weights`` rebuilds ``get_expert_mapping`` (three
    entries per expert plus the fused-checkpoint entries) and indexes it by
    expert on every call. A model that hands it one checkpoint tensor per call
    (qwen4_exp) pays that per expert tensor, for other ranks' experts too:
    1.7 ms at 512 experts, ~150k expert tensors per EP rank. The mapping is a
    function of the call's arguments and of the layer's checkpoint names and
    expert counts, which make up the cache key. The first cache hit of each key
    is compared with a fresh build.
    """
    from vllm.model_executor.layers.fused_moe import routed_experts

    cls = routed_experts.RoutedExperts
    if getattr(cls, "_tpu_expert_mapping_cache_patch", False):
        return
    orig_get_expert_mapping = cls.get_expert_mapping
    orig_index = routed_experts._index_expert_mapping

    @functools.wraps(orig_get_expert_mapping)
    def get_expert_mapping(self, *args, **kwargs):
        moe_config = self.moe_config
        key = (
            args,
            tuple(sorted(kwargs.items())),
            self.ckpt_gate_proj_name,
            self.ckpt_down_proj_name,
            self.ckpt_up_proj_name,
            self.lora_base_layer_prefix,
            moe_config.num_experts,
            moe_config.num_logical_experts,
            moe_config.is_act_and_mul,
            self.expert_map_manager.num_fused_shared_experts,
        )
        cache = self.__dict__.setdefault("_tpu_expert_mapping_cache", {})
        entry = cache.get(key)
        if entry is None:
            indexed = _IndexedExpertMapping(
                orig_get_expert_mapping(self, *args, **kwargs)
            )
            indexed.expert_index = orig_index(indexed)
            cache[key] = [indexed, False]
            _expert_mapping_cache_stats["built"] += 1
            return indexed
        mapping, checked = entry
        if not checked:
            if orig_get_expert_mapping(self, *args, **kwargs) != mapping:
                raise RuntimeError(
                    f"Expert mapping of {self.layer_name} changed between calls "
                    "with the same layer configuration"
                )
            entry[1] = True
            _expert_mapping_cache_stats["verified"] += 1
        return mapping

    def _index_expert_mapping(mapping):
        if isinstance(mapping, _IndexedExpertMapping):
            return mapping.expert_index
        return orig_index(mapping)

    cls.get_expert_mapping = get_expert_mapping
    routed_experts._index_expert_mapping = _index_expert_mapping
    cls._tpu_expert_mapping_cache_patch = True
    logger.info(
        "Applied TPU patch: RoutedExperts builds its checkpoint expert mapping "
        "once per layer."
    )


def patch_moe_expert_write_staging() -> None:
    """Load expert parameters through host stand-ins written to the device
    once each.

    Every per-expert copy into a device parameter uploads its source and runs
    as its own program that rewrites the whole parameter; a stage holding
    whole experts (no expert parallelism) spends tens of minutes on those
    programs and holds its expert weights twice by the end of loading.
    A stand-in is written when its last expert lands, or at the end of
    loading if the loader never completes it, in slices of
    ``_UPLOAD_CHUNK_BYTES`` joined on the device. Only a parameter written
    early, to keep at most ``_MAX_STAGED`` stand-ins alive, gets further
    writes: its remaining experts go through the direct path. Experts the
    loader never writes (padding experts) stay uninitialized, as they would
    on the device.
    """
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.model_loader import base_loader

    if getattr(RoutedExperts, "_tpu_expert_staging_patch", False):
        return
    stager = ExpertParamStager()
    orig_weight_loader = RoutedExperts.weight_loader
    orig_process = base_loader.process_weights_after_loading
    calls = [0]

    # wraps keeps the attributes model loaders read off the upstream
    # loader, such as ``supports_moe_loading``.
    @functools.wraps(orig_weight_loader)
    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        # Experts of other ranks and parameters already written early take
        # the direct path, which skips or writes them as before.
        if (
            param.data.device.type != "tpu"
            or not stager.staging(param)
            or self._map_global_expert_id_to_local_expert_id(expert_id) == -1
        ):
            return orig_weight_loader(
                self,
                param,
                loaded_weight,
                weight_name,
                shard_id,
                expert_id,
                return_success=return_success,
            )
        result = orig_weight_loader(
            self,
            stager.host_param(param),
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=return_success,
        )
        if result is not False:
            stager.written(param, expert_id, shard_id)
        calls[0] += 1
        if calls[0] % 1000 == 0:
            logger.debug(
                "Expert writes: %d, parameters staged: %d, rss=%.1f GiB",
                calls[0],
                len(stager),
                _rss_gib(),
            )
        return result

    def process_weights_after_loading(model, model_config, target_device):
        nonlocal stager
        during_load = stager.flushed
        stager.flush_all()
        logger.info(
            "Expert parameters written to the device: %d as their last "
            "expert landed, %d at the end of loading.",
            during_load,
            stager.flushed - during_load,
        )
        # Weight post-processing replaces the expert parameters (e.g.
        # layers/adapter/quantization/unquantized.py), so id(param) keys in the
        # stager go stale once orig_process runs. Swap in a fresh stager so a
        # later load (e.g. a draft model) starts with clean state and its own
        # flushed count.
        stager = ExpertParamStager()
        calls[0] = 0
        return orig_process(model, model_config, target_device)

    RoutedExperts.weight_loader = weight_loader
    RoutedExperts._tpu_expert_staging_patch = True
    base_loader.process_weights_after_loading = process_weights_after_loading
    logger.info(
        "Applied TPU patch: expert parameters are staged on the host "
        "and written to the device once each."
    )


def patch_expert_placement_routers() -> None:
    """Renumber placed MoE layers' routers after every model's weights load.

    TPU_EXPERT_PLACEMENT loads a placed layer's experts in slot order
    (``expert_placement.apply``, from the TPU MoE runner). Its router has to
    be renumbered the same way once the checkpoint is written and before
    process_weights_after_loading stages anything derived from it. Every model
    a loader builds, a drafter included, passes through here between the two,
    so no model needs code of its own.
    """
    from vllm.model_executor.model_loader import base_loader

    orig_process = base_loader.process_weights_after_loading
    if getattr(orig_process, "_tpu_renumbers_expert_routers", False):
        return

    @functools.wraps(orig_process)
    def process_weights_after_loading(model, model_config, target_device):
        from vllm_torchtpu.layers.adapter import expert_placement

        expert_placement.permute_routers(model)
        return orig_process(model, model_config, target_device)

    typing.cast(
        typing.Any, process_weights_after_loading
    )._tpu_renumbers_expert_routers = True
    base_loader.process_weights_after_loading = process_weights_after_loading


def patch_attn_out_relayout_tags() -> None:
    """Tag FP8 attention `o_proj` layers after every model's weights load."""
    from vllm.model_executor.model_loader import base_loader

    orig_process = base_loader.process_weights_after_loading
    if getattr(orig_process, "_tpu_tags_attn_out_relayout", False):
        return

    @functools.wraps(orig_process)
    def process_weights_after_loading(model, model_config, target_device):
        from vllm_torchtpu.layers.adapter.quantization.fp8 import (
            tag_attn_out_relayout_projections,
        )

        result = orig_process(model, model_config, target_device)
        tagged = tag_attn_out_relayout_projections(model)
        logger.info(
            "Fenced the input of %d FP8 attention o_proj layers to keep "
            "the attention-output relayout in bf16.",
            tagged,
        )
        return result

    typing.cast(
        typing.Any, process_weights_after_loading
    )._tpu_tags_attn_out_relayout = True
    base_loader.process_weights_after_loading = process_weights_after_loading
