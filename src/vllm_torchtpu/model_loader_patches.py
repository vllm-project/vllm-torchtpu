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

import functools
import gc
import json
import os
import struct
import threading
import time
import typing
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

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


def _compute_local_expert_ids() -> set[int] | None:
    """Local expert ids for this rank, or None when filtering is off.

    Mirrors ``DefaultModelLoader._init_ep_weight_filter`` (vLLM 0.26) so the
    fetch-time filter and the FusedMoE expert map agree by construction.
    """
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.model_loader import default_loader

    vllm_config = get_current_vllm_config()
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
        try:
            return original_load_weights(self, model, model_config)
        finally:
            self._loading_model = None

    def _get_weights_iterator(
        self,
        model_or_path: str,
        revision: str | None,
        is_unused_weight: Callable[[str], bool] | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        try:
            local_expert_ids = _compute_local_expert_ids()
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
    path: str, local_expert_ids: set[int]
) -> list[tuple[int, int]]:
    """Merged [start, end) file offsets of the tensors this rank keeps."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    base = 8 + header_len
    spans = sorted(
        (base + v["data_offsets"][0], base + v["data_offsets"][1])
        for name, v in header.items()
        if name != "__metadata__" and not _should_skip(name, local_expert_ids)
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
    num_threads: int,
    block_size: int,
) -> None:
    """Read this rank's tensors into the page cache in a background thread.

    Reads go in the iterator's file order, in ``block_size`` chunks over
    ``num_threads`` threads, so the lazy safetensors iterator that follows
    finds its pages cached. Dense tensors are kept by every rank; ranks on
    one host share those pages.
    """

    def run() -> None:
        start = time.perf_counter()
        fds: list[int] = []
        jobs: list[tuple[int, int, int]] = []
        try:
            for path in sorted_files:
                fd = os.open(path, os.O_RDONLY)
                fds.append(fd)
                for lo, hi in _local_tensor_ranges(path, local_expert_ids):
                    jobs.extend(
                        (fd, off, min(block_size, hi - off))
                        for off in range(lo, hi, block_size)
                    )
            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                total = sum(
                    executor.map(lambda j: len(os.pread(j[0], j[2], j[1])), jobs)
                )
            elapsed = time.perf_counter() - start
            logger.info(
                "[ep-prefetch] read %.1f GiB of local tensors from %d files in "
                "%.1f s (%.2f GiB/s)",
                total / 2**30,
                len(sorted_files),
                elapsed,
                total / 2**30 / max(elapsed, 1e-9),
            )
        except Exception:
            logger.warning("[ep-prefetch] prefetch failed", exc_info=True)
        finally:
            for fd in fds:
                os.close(fd)

    logger.info(
        "[ep-prefetch] started: %d files, %d local experts, num_threads=%d, "
        "block_size=%d bytes",
        len(sorted_files),
        len(local_expert_ids),
        num_threads,
        block_size,
    )
    threading.Thread(target=run, name="ep-range-prefetch", daemon=True).start()


def _evict_one_checkpoint_file(fpath: str) -> float | None:
    if not os.path.isfile(fpath):
        return None
    try:
        file_size_gb = os.path.getsize(fpath) / (1024**3)
        with open(fpath, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        logger.info(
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
    """Drop clean host page cache for weight files via posix_fadvise."""
    if not files:
        return
    max_workers = min(len(files), os.cpu_count() or 32)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        sizes = list(executor.map(_evict_one_checkpoint_file, files))
    evicted_count = sum(s is not None for s in sizes)
    evicted_gb = sum(s for s in sizes if s is not None)
    gc.collect()
    logger.info(
        "[tpu-model-loader] Evicted %d weight files (%.2f GB) from host page cache.",
        evicted_count,
        evicted_gb,
    )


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
    otherwise re-read it from cold disk right after it was evicted.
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


# Weight files loaded by DefaultModelLoader and not yet evicted, in load order.
_loaded_weight_files: dict[str, None] = {}


def evict_loaded_weights_page_cache() -> None:
    """Evict host page cache for every weight file loaded so far.

    Called by the runner after the target and any draft model are loaded.
    """
    if not envs.TPU_EVICT_WEIGHTS_PAGE_CACHE or not _loaded_weight_files:
        return
    files = list(_loaded_weight_files)
    _loaded_weight_files.clear()
    # Host page cache is shared across ranks; only local rank 0 issues the eviction
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    if local_rank != 0:
        return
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


TARGET_LM_HEAD_MODE_ATTR = "_tpu_target_lm_head_mode"
_TARGET_FP8_LM_HEAD_MODES = frozenset({"off", "w8a8", "w8a16", "bf16_hv"})
_TARGET_FP8_UNBOUNDED_W8A16_ROWS = 1 << 30
_UNQUANTIZED_HEAD_METHOD_NAMES = frozenset(
    {"UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"}
)


class _TargetFp8LMHeadMethod:
    """Minimal quant_method bridge for a per-channel FP8 (H, V) target lm_head."""

    def __init__(
        self, matmul_fn: typing.Callable[..., typing.Any], w8a16_max_rows: int
    ):
        self._matmul_fn = matmul_fn
        self.w8a16_max_rows = w8a16_max_rows

    def apply(
        self,
        layer: typing.Any,
        x: typing.Any,
        bias: typing.Any | None = None,
    ) -> typing.Any:
        out = self._matmul_fn(
            x,
            layer.weight,
            layer.weight_scale,
            w8a16_max_rows=self.w8a16_max_rows,
        )
        if bias is not None:
            out = out + bias
        return out


class _TargetTransposedLMHeadMethod:
    """Minimal quant_method bridge for a pre-transposed (H, V) target lm_head."""

    def apply(
        self,
        layer: typing.Any,
        x: typing.Any,
        bias: typing.Any | None = None,
    ) -> typing.Any:
        import torch

        out = torch.matmul(x, layer.weight)
        if bias is not None:
            out = out + bias
        return out


def _is_tied_embeddings_config(model_config: typing.Any) -> bool:
    hf_cfg = getattr(model_config, "hf_config", None)
    if hf_cfg is None:
        return False
    if bool(getattr(hf_cfg, "tie_word_embeddings", False)):
        return True
    text_cfg = getattr(hf_cfg, "text_config", None)
    return bool(getattr(text_cfg, "tie_word_embeddings", False))


def patch_target_fp8_lm_head(
    model: typing.Any, model_config: typing.Any | None = None
) -> int:
    """Opt-in in-place (H, V) transpose or per-channel FP8 replacement of lm_head.

    Runs after weight loading (before KV cache sizing and draft lm_head sharing)
    so the original (V, H) BF16 buffer is freed and sharded drafts automatically
    share the converted head with zero extra HBM. Controlled by
    ``TPU_TARGET_FP8_LM_HEAD`` (default ``"off"``).
    """
    mode = envs.TPU_TARGET_FP8_LM_HEAD
    if mode not in _TARGET_FP8_LM_HEAD_MODES:
        raise ValueError(
            f"Invalid TPU_TARGET_FP8_LM_HEAD={mode!r}; expected one of "
            f"{sorted(_TARGET_FP8_LM_HEAD_MODES)}."
        )
    if mode == "off":
        return 0
    if envs.TPU_DP_VOCAB_PARALLEL:
        logger.warning_once(
            "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: incompatible with "
            "TPU_DP_VOCAB_PARALLEL=1.",
            mode,
        )
        return 0
    if not getattr(model, "has_own_lm_head", True):
        return 0
    if _is_tied_embeddings_config(model_config):
        logger.warning_once(
            "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: tie_word_embeddings is True.",
            mode,
        )
        return 0

    import torch
    from vllm.lora.layers import LogitsProcessorWithLoRA

    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
        _get_quantized_matmul_op,
        quantized_matmul,
    )
    from vllm_torchtpu.layers.core.quantization import quantize_tensor
    from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

    # Count direct parameter occurrences across all modules so tied weights
    # (e.g. lm_head.weight shared with embed_tokens.weight) are never mutated.
    param_counts: dict[int, int] = {}
    for mod in model.modules():
        for p in mod.parameters(recurse=False):
            pid = id(p)
            param_counts[pid] = param_counts.get(pid, 0) + 1

    patched = 0
    seen_heads: set[int] = set()
    for mod in model.modules():
        processor: typing.Any = getattr(mod, "logits_processor", None)
        head: typing.Any = getattr(mod, "lm_head", None)
        if processor is None or head is None or id(head) in seen_heads:
            continue
        seen_heads.add(id(head))
        if getattr(head, WEIGHT_FLIPPED_ATTR, False) or getattr(
            head, TARGET_LM_HEAD_MODE_ATTR, None
        ):
            continue
        if getattr(head, KEEP_VLLM_LAYOUT_ATTR, False):
            logger.warning_once(
                "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: lm_head requests vLLM layout.",
                mode,
            )
            continue
        if isinstance(processor, LogitsProcessorWithLoRA) or hasattr(
            head, "base_layer"
        ):
            logger.warning_once(
                "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: LoRA head/processor is not "
                "supported.",
                mode,
            )
            continue
        qmethod_name = type(getattr(head, "quant_method", None)).__name__
        if qmethod_name not in _UNQUANTIZED_HEAD_METHOD_NAMES:
            logger.warning_once(
                "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: unsupported lm_head "
                "quant_method (%s).",
                mode,
                qmethod_name,
            )
            continue
        weight: typing.Any = getattr(head, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            logger.warning_once(
                "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: lm_head.weight is not a "
                "2-D float16/bfloat16/float32 tensor.",
                mode,
            )
            continue
        if param_counts.get(id(weight), 0) > 1:
            logger.warning_once(
                "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: lm_head.weight is shared "
                "with another module parameter (tied embeddings).",
                mode,
            )
            continue
        head_dtype = getattr(processor, "head_dtype", None)
        if head_dtype is not None and head_dtype != weight.dtype:
            logger.warning_once(
                "Ignoring TPU_TARGET_FP8_LM_HEAD=%s: logits_processor.head_dtype "
                "(%s) differs from lm_head.weight dtype (%s).",
                mode,
                head_dtype,
                weight.dtype,
            )
            continue

        old_bytes = weight.numel() * weight.element_size()
        with torch.no_grad():
            if mode == "bf16_hv":
                weight_hv = fresh_buffer(weight.data.transpose(0, 1))
                del head.weight
                del weight
                head.weight = torch.nn.Parameter(weight_hv, requires_grad=False)
                if weight_hv.device.type == "tpu":
                    synchronize_tensors([weight_hv], wait=True)
                head.quant_method = _TargetTransposedLMHeadMethod()
                new_bytes = weight_hv.numel() * weight_hv.element_size()
                logger.info(
                    "TPU_TARGET_FP8_LM_HEAD=bf16_hv: transposed target lm_head "
                    "to %s (dtype=%s, %.2f -> %.2f MiB/rank, delta=%+.2f MiB/rank).",
                    list(weight_hv.shape),
                    weight_hv.dtype,
                    old_bytes / (1024 * 1024),
                    new_bytes / (1024 * 1024),
                    (new_bytes - old_bytes) / (1024 * 1024),
                )
            else:
                weight_f32 = weight.data.to(torch.float32)
                weight_q, weight_scale = quantize_tensor(
                    weight_f32, quant_dtype=torch.float8_e4m3fn, axis=-1
                )
                del weight_f32
                if weight_scale.ndim == 2 and weight_scale.shape[-1] == 1:
                    weight_scale = weight_scale.squeeze(-1)
                weight_q = fresh_buffer(weight_q.transpose(0, 1))
                weight_scale = fresh_buffer(weight_scale.to(torch.float32))
                del head.weight
                del weight
                head.weight = torch.nn.Parameter(weight_q, requires_grad=False)
                head.weight_scale = torch.nn.Parameter(
                    weight_scale, requires_grad=False
                )
                if weight_q.device.type == "tpu":
                    synchronize_tensors([weight_q, weight_scale], wait=True)
                    _get_quantized_matmul_op()
                w8a16_max_rows = (
                    0 if mode == "w8a8" else _TARGET_FP8_UNBOUNDED_W8A16_ROWS
                )
                head.quant_method = _TargetFp8LMHeadMethod(
                    quantized_matmul, w8a16_max_rows
                )
                new_bytes = (
                    weight_q.numel() * weight_q.element_size()
                    + weight_scale.numel() * weight_scale.element_size()
                )
                logger.info(
                    "TPU_TARGET_FP8_LM_HEAD=%s: replaced target lm_head with "
                    "per-channel FP8 %s (scale %s, %.2f -> %.2f MiB/rank, "
                    "delta=%+.2f MiB/rank).",
                    mode,
                    list(weight_q.shape),
                    list(weight_scale.shape),
                    old_bytes / (1024 * 1024),
                    new_bytes / (1024 * 1024),
                    (new_bytes - old_bytes) / (1024 * 1024),
                )
        setattr(head, WEIGHT_FLIPPED_ATTR, True)
        setattr(head, TARGET_LM_HEAD_MODE_ATTR, mode)
        patched += 1
    return patched


GEMMA_UNIT_OFFSET_BAKED_ATTR = "_tpu_gemma_unit_offset_baked"


def patch_fp32_weight_prepromote(model: torch.nn.Module) -> int:
    """Pre-promote BF16 norm and GDN conv1d/dt_bias weights to FP32 at load time.

    Bit-exact (0 ULP): for GemmaRMSNorm, bakes 1.0 + weight.float() in FP32,
    marks the module with GEMMA_UNIT_OFFSET_BAKED_ATTR so fused norm kernels do
    not double-add 1.0, and binds forward/_forward_method/forward_native to the
    unit-offset-free vllm.ir RMSNorm path.
    """
    if not envs.TPU_FP32_PREPROMOTE_NORM_CONV_WEIGHTS:
        return 0

    from vllm import ir
    from vllm.model_executor.layers.layernorm import (
        GemmaRMSNorm,
        RMSNorm,
        RMSNormGated,
    )

    from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
        VllmGatedDeltaNetAttention,
    )
    from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

    # Skip q_norm/k_norm if an attention module calls a fused kernel that reads
    # raw .weight directly with an internal norm_beta=1.0 offset.
    skip_gemma_ids: set[int] = set()
    for module in model.modules():
        if getattr(module, "use_fused_qk_norm_rope_gate", False):
            for attr in ("q_norm", "k_norm"):
                sub = getattr(module, attr, None)
                if sub is not None:
                    skip_gemma_ids.add(id(sub))

    def _make_baked_gemma_forward(mod: typing.Any):
        def _baked_forward(
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            if residual is None:
                return ir.ops.rms_norm(x, mod.weight, mod.variance_epsilon)
            return ir.ops.fused_add_rms_norm(
                x, residual, mod.weight, mod.variance_epsilon
            )

        return _baked_forward

    gemma_cnt = 0
    norm_cnt = 0
    gdn_cnt = 0
    extra_bytes = 0
    tpu_tensors: list[torch.Tensor] = []

    def _promote_param(
        param: typing.Any, *, add_one: bool = False
    ) -> torch.Tensor | None:
        nonlocal extra_bytes
        if (
            not isinstance(param, torch.Tensor)
            or param.is_meta
            or param.dtype != torch.bfloat16
        ):
            return None
        old_bytes = param.numel() * param.element_size()
        src = param.detach().to(torch.float32)
        if add_one:
            src = src + 1.0
        promoted = fresh_buffer(src)
        param.data = promoted
        extra_bytes += promoted.numel() * promoted.element_size() - old_bytes
        if promoted.device.type == "tpu":
            tpu_tensors.append(promoted)
        return promoted

    with torch.no_grad():
        for module in model.modules():
            if (
                isinstance(module, GemmaRMSNorm)
                and type(module).forward_native is GemmaRMSNorm.forward_native
                and id(module) not in skip_gemma_ids
                and not getattr(module, GEMMA_UNIT_OFFSET_BAKED_ATTR, False)
            ):
                if (
                    _promote_param(getattr(module, "weight", None), add_one=True)
                    is not None
                ):
                    mod_any = typing.cast(typing.Any, module)
                    baked_fn = _make_baked_gemma_forward(mod_any)
                    setattr(mod_any, GEMMA_UNIT_OFFSET_BAKED_ATTR, True)
                    mod_any._forward_method = baked_fn
                    mod_any.forward = baked_fn
                    mod_any.forward_native = baked_fn
                    gemma_cnt += 1
            elif isinstance(module, (RMSNorm, RMSNormGated)):
                if _promote_param(getattr(module, "weight", None)) is not None:
                    norm_cnt += 1
            elif isinstance(module, VllmGatedDeltaNetAttention):
                conv1d = getattr(module, "conv1d", None)
                if (
                    conv1d is not None
                    and _promote_param(getattr(conv1d, "weight", None)) is not None
                ):
                    gdn_cnt += 1
                for attr in ("dt_bias", "A_log"):
                    if _promote_param(getattr(module, attr, None)) is not None:
                        gdn_cnt += 1

    if tpu_tensors:
        synchronize_tensors(tpu_tensors, wait=True)

    total = gemma_cnt + norm_cnt + gdn_cnt
    if total > 0:
        logger.info(
            "TPU_FP32_PREPROMOTE_NORM_CONV_WEIGHTS=1: promoted %d weight(s) to "
            "float32 on %s (gemma_baked=%d, rms_norm=%d, gdn_conv_dt=%d, "
            "delta=+%.2f MiB/rank).",
            total,
            type(model).__name__,
            gemma_cnt,
            norm_cnt,
            gdn_cnt,
            extra_bytes / (1024 * 1024),
        )
    return total


def patch_attn_out_relayout_tags() -> None:
    """Tag FP8 attention `o_proj` layers after every model's weights load."""
    from vllm.model_executor.model_loader import base_loader

    orig_process = base_loader.process_weights_after_loading
    if getattr(orig_process, "_tpu_tags_attn_out_relayout", False):
        return

    @functools.wraps(orig_process)
    def process_weights_after_loading(model, model_config, target_device):
        from vllm_torchtpu.layers.adapter.fused_fp8_act_quant import (
            patch_fused_fp8_mlp,
        )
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
        patch_fp32_weight_prepromote(model)
        patch_fused_fp8_mlp(model)
        patch_target_fp8_lm_head(model, model_config)
        return result

    typing.cast(
        typing.Any, process_weights_after_loading
    )._tpu_tags_attn_out_relayout = True
    base_loader.process_weights_after_loading = process_weights_after_loading
