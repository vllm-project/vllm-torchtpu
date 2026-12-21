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
import dataclasses
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    SupportsEncoderCudaGraph,
    supports_encoder_cudagraph,
)
from vllm.model_executor.models.utils import scatter_output_slices
from vllm.utils.jsontree import json_map_leaves
from vllm.v1.worker.encoder_cudagraph import (
    CaptureAxisKeys,
    EncoderCudaGraphManager,
)
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.collectives import isolated_collective
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.multimodal.mm_host_copy_patch import concat_rows
from vllm_torchtpu.runner.mm_encoder_rows import EncoderRows
from vllm_torchtpu.runner.mm_video_chunking import (
    embed_multimodal_chunked,
    get_video_chunk_patch_size,
)
from vllm_torchtpu.runner.vllm_v1.worker import gpu_model_runner
from vllm_torchtpu.utils import align_to, override_attribute, synchronize_tensors

logger = init_logger(__name__)


@runtime_checkable
class SupportsAudioEncoderWarmup(Protocol):
    """Capability of a model whose audio encoder runs bucketed shapes, which
    the runner's warmup compiles before serving."""

    def precompile_audio_encoder(self, max_step_tokens: int) -> None:
        """Run every audio shape reachable within ``max_step_tokens``."""
        ...


@dataclasses.dataclass(frozen=True)
class HostRowSlices:
    """Items' host rows in item order, which `rows_to_device` uploads in chunks
    of the budget instead of joining them on the host."""

    parts: tuple[torch.Tensor, ...]

    def joined(self) -> torch.Tensor:
        """The rows as one host tensor, as upstream's item selection joins them."""
        return concat_rows(self.parts)


@runtime_checkable
class SupportsEncoderBudgetInputs(Protocol):
    """Capability of a model that builds a budget graph's inputs at the
    budget's shapes, so their device ops compile once per budget, not once
    per item layout (see `MMEncoderManager._run_budget_graph`). It also
    declares that every encoder output comes from the budget graphs, which
    row handles need (`row_handles_reason`)."""

    def prepare_encoder_budget_inputs(
        self,
        mm_kwargs: dict[str, Any] | None,
        template: dict[str, torch.Tensor],
        upload: Callable[[torch.Tensor], torch.Tensor],
    ) -> Mapping[str, torch.Tensor | HostRowSlices | None]:
        """The vision tower's inputs at `template`'s shapes.

        - Pixels may stay on the host as `HostRowSlices`, which the manager
          uploads; other host tensors reach the device by `upload`.
        - `mm_kwargs=None` builds a stand-in that fills the budget (warm-up).
        """
        ...


def _joined(mm_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """`mm_kwargs` with each `HostRowSlices` joined, as upstream's item
    selection gives it."""
    return {
        key: value.joined() if isinstance(value, HostRowSlices) else value
        for key, value in mm_kwargs.items()
    }


def _to_device(
    mm_kwargs: Mapping[str, Any], device: torch.device, keep_on_cpu: Collection[str]
) -> dict[str, Any]:
    """A host batch as vLLM uploads it: `_joined`, and every tensor on
    `device` except the fields vLLM keeps on the CPU."""
    return {
        key: value
        if key in keep_on_cpu
        else json_map_leaves(
            lambda x: x.to(device) if isinstance(x, torch.Tensor) else x, value
        )
        for key, value in _joined(mm_kwargs).items()
    }


# Host rows reach the device as ROW_CHUNKS chunks of 1/ROW_CHUNKS of a budget's
# rows (`rows_to_device`), so no device program depends on the row count. Each
# transfer holds up the H2D copies after it, so the fewest chunks win; 2 cover
# without a host copy any batch of at least half its template's rows, as an
# image batch past the next smaller budget is.
ROW_CHUNKS = 2


def _upload_row_chunk(
    chunk_host: torch.Tensor,
    upload: Callable[[torch.Tensor], torch.Tensor],
    tp_group: Any | None,
) -> torch.Tensor:
    """Upload one static-shaped host chunk, sharding across TP ranks when
    `tp_group` is supplied and `chunk_host.shape[0]` is divisible by TP size.

    Every guard depends only on the static budget template shape and the
    rank-invariant TP group, so all TP ranks execute identical collectives.
    `uint8` pixel payloads travel as `int8` (zero-copy bit-reinterpretation),
    which every TPU collective group supports natively.
    """
    chunk_rows = chunk_host.shape[0]
    if tp_group is not None:
        if chunk_rows % tp_group.world_size == 0:
            shard_rows = chunk_rows // tp_group.world_size
            rank = tp_group.rank_in_group
            local_host = chunk_host[rank * shard_rows : (rank + 1) * shard_rows]
            if not local_host.is_contiguous():
                local_host = local_host.contiguous()
            if local_host.dtype == torch.uint8:
                local_dev = upload(local_host.view(torch.int8))
                return tp_group.all_gather(local_dev, dim=0).view(torch.uint8)
            local_dev = upload(local_host)
            return tp_group.all_gather(local_dev, dim=0)
        logger.warning_once(
            "VLLM_TPU_MM_TP_SHARDED_H2D skipped for chunk_rows=%d not divisible "
            "by tp_size=%d; falling back to full H2D upload.",
            chunk_rows,
            tp_group.world_size,
        )
    if not chunk_host.is_contiguous():
        chunk_host = chunk_host.contiguous()
    return upload(chunk_host)


def rows_to_device(
    slices: HostRowSlices,
    template: torch.Tensor,
    upload: Callable[[torch.Tensor], torch.Tensor],
    *,
    tp_group: Any | None = None,
) -> torch.Tensor:
    """The rows of `slices`, zero-padded to `template`'s shape and dtype, on its
    device, uploaded by `upload` (see `MMEncoderManager.upload`).

    - The host span holding the parts uploads as ROW_CHUNKS views spread
      evenly over it, overlapping when it is shorter than the budget.
    - When `tp_group` is provided and the chunk row count divides evenly by
      `tp_group.world_size`, each TP rank uploads only its `1/TP` contiguous
      row shard and reconstructs the chunk via `tp_group.all_gather(dim=0)`.
    - A gather by a host-built index picks each part's rows in order, and the
      padding rows from a zero row.
    - The device ops so have the budget's shapes only, and fuse with the
      budget-inputs hook's into one program per budget.
    """
    parts = slices.parts
    rows, rest = template.shape[0], tuple(template.shape[1:])
    size = -(-rows // ROW_CHUNKS)
    span, offsets = _span(parts, rows)
    if span.shape[0] < size:
        # Shorter than one chunk (the smallest budgets, or a template sized for
        # videos): pad it on the host.
        span = torch.cat([span, span.new_zeros(size - span.shape[0], *rest)])
    last = span.shape[0] - size
    starts = np.linspace(0, last, ROW_CHUNKS).round().astype(np.int64)
    chunks = [
        _upload_row_chunk(span[start : start + size], upload, tp_group)
        for start in starts
    ]
    at = np.concatenate(
        [np.arange(o, o + p.shape[0]) for o, p in zip(offsets, parts, strict=True)]
    )
    chunk = np.searchsorted(starts, at, side="right") - 1
    index = np.full(rows, ROW_CHUNKS * size, dtype=np.int64)  # the zero row
    index[: len(at)] = chunk * size + at - starts[chunk]
    source = torch.cat([*chunks, chunks[0].new_zeros(1, *rest)])
    return source[upload(torch.from_numpy(index))].to(template.dtype)


def _span(parts: tuple[torch.Tensor, ...], rows: int) -> tuple[torch.Tensor, list[int]]:
    """A host tensor holding every part, and each part's first row in it: a
    view of the parts' own storage when they are row slices of one tensor
    within `rows` rows of each other, else a concatenation."""
    first = parts[0]
    row = first[0].numel() if first.shape[0] else 0
    if row and all(
        p.is_contiguous()
        and p.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        and (p.storage_offset() - first.storage_offset()) % row == 0
        for p in parts
    ):
        base = min(p.storage_offset() for p in parts)
        end = max(p.storage_offset() + p.numel() for p in parts)
        if end - base <= rows * row:
            shape = ((end - base) // row, *first.shape[1:])
            span = first.as_strided(shape, first.stride(), base)
            return span, [(p.storage_offset() - base) // row for p in parts]
    starts = np.cumsum([0] + [p.shape[0] for p in parts[:-1]])
    return concat_rows(parts), [int(s) for s in starts]


# TODO(https://github.com/vllm-project/vllm/issues/74364):
# replace this module-global patch of the V1 runner copy with an opt-in
# host-input seam on vLLM's encoder runner.
@contextmanager
def host_encoder_batches(runner: Any) -> Iterator[None]:
    """Hand the encoder manager this step's batches on the host.

    - Only for a manager that takes them (`MMEncoderManager.enable_host_batches`)
      and a step whose modalities it all encodes; others upload as before.
    - The model's `prepare_encoder_budget_inputs` gives each budget graph the
      pixels as `HostRowSlices`, which reach the device in chunks of the
      budget (`rows_to_device`): no device program takes an item's patch count.
    """
    manager = runner.encoder_cudagraph_manager
    if not isinstance(manager, MMEncoderManager) or not manager.takes_host_batches:
        yield
        return
    upstream = gpu_model_runner.group_and_batch_mm_kwargs

    def group_and_batch(mm_kwargs, *, device=None, pin_memory=False):
        manager.host_batches = all(
            manager.supports_modality(modality) for modality, _ in mm_kwargs
        )
        if not manager.host_batches:
            return upstream(mm_kwargs, device=device, pin_memory=pin_memory)
        manager.keep_on_cpu = {
            key
            for _, item in mm_kwargs
            for key, elem in item.items()
            if elem.field.keep_on_cpu
        }
        return upstream(mm_kwargs)

    gpu_model_runner.group_and_batch_mm_kwargs = group_and_batch
    try:
        yield
    finally:
        gpu_model_runner.group_and_batch_mm_kwargs = upstream
        manager.host_batches = False


def _group_encoder_items(
    tokens: list[tuple[int, ...]], limits: tuple[int, ...], max_items: int
) -> list[list[int]]:
    """Greedily group item indices, fewest tokens first, into batches.

    Each batch holds at most ``max_items`` items whose per-path token sums
    (``tokens[i][p]`` for path ``p``) stay within ``limits[p]``. An item that
    alone exceeds a limit gets its own batch.
    """
    groups: list[list[int]] = []
    group: list[int] = []
    totals = [0] * len(limits)
    for index in sorted(range(len(tokens)), key=lambda i: sum(tokens[i])):
        counts = tokens[index]
        if group and (
            len(group) == max_items
            or any(
                total + count > limit
                for total, count, limit in zip(totals, counts, limits, strict=True)
            )
        ):
            groups.append(group)
            group, totals = [], [0] * len(limits)
        group.append(index)
        totals = [total + count for total, count in zip(totals, counts, strict=True)]
    if group:
        groups.append(group)
    return groups


def _pack_encoder_items(
    tokens: list[int], budgets: list[int], max_items: int
) -> list[tuple[list[int], int]]:
    for count in tokens:
        if not 0 < count <= budgets[-1]:
            raise ValueError(
                f"Coordinated encoding requires each image to fit "
                f"an encoder graph bucket; got {count} tokens, maximum {budgets[-1]}"
            )
    groups = _group_encoder_items(
        [(count,) for count in tokens], (budgets[-1],), max_items
    )
    return [
        (group, next(b for b in budgets if b >= sum(tokens[i] for i in group)))
        for group in groups
    ]


class MMEncoderManager(EncoderCudaGraphManager):
    """Per-budget PyTorch XLA-cache manager for the vision encoder forward.

    Vision encoders (e.g. ViTs in Qwen2.5-VL / Qwen3-VL) produce variable
    token counts based on dynamic image resolutions and aspect ratios.
    On TPU, dynamic tensor shapes trigger expensive XLA JIT recompilations
    on every distinct image size. While GPU vLLM uses CUDA Graphs with fixed
    replay buffers to avoid launch overhead, TPU requires static XLA
    compilation. ``MMEncoderManager`` solves this by mapping dynamic
    multimodal inputs into a discrete set of static token budgets
    (e.g., 256, 512, 1024, 2048), zero-padding inputs to match pre-compiled templates.

    How it is used:
        1. Initialization: Created by ``maybe_create_mm_encoder_manager`` during
           runner setup. It pre-allocates dummy CPU input templates for each token
           budget and compiles the model's ``encoder_cudagraph_forward`` via
           ``torch.compile(backend="tpu", fullgraph=True, dynamic=False)``.
        2. Warmup: During ``capture_model()``, ``precompile_vision_encoder()``
           runs a dummy forward pass for every budget in ``self.token_budgets``
           to prime the XLA binary cache before serving traffic begins.
        3. Runtime: During request execution, incoming multimodal items are
           greedily packed into the smallest fitting token budget. Dynamic inputs
           are zero-padded to the static budget template via ``_pad_to_template``,
           executed through the compiled XLA graph via ``_run_budget_graph``,
           and the resulting embeddings are cached for the decoder.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        vllm_model: torch.nn.Module,
    ) -> None:
        """Initialize the MMEncoderManager with budget templates and XLA cache.

        Args:
            vllm_config: The global vLLM configuration.
            device: Target torch device (TPU) where operations run.
            vllm_model: The underlying multimodal model module.
        """
        super().__init__(
            vllm_config=vllm_config,
            device=device,
            dtype=cast(torch.dtype, vllm_config.model_config.dtype),
            # maybe_create_mm_encoder_manager checks supports_encoder_cudagraph.
            model=cast(SupportsEncoderCudaGraph, vllm_model),
        )
        if self._capture_axes:
            raise ValueError("TPU encoder budget templates do not support capture axes")

        self.use_dp = encodes_data_parallel(vllm_config, vllm_model)

        # Create dummy input templates for every budget size and path directly
        # from self.path_token_budgets prepared by EncoderCudaGraphManager.
        # Built without autograd and detached: some templates derive from or
        # return parameters directly (e.g. Kimi-K3's `pos_embeds`), and a
        # template that requires grad is a different Dynamo guard than the
        # `no_grad` replay inputs, so replays that bypass the template would
        # recompile every budget.
        with torch.no_grad():
            self.budget_templates: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
            for path, budgets in self.path_token_budgets.items():
                templates: dict[int, dict[str, torch.Tensor]] = {}
                for budget in budgets:
                    if budget <= 0:
                        continue
                    capture = self.model.prepare_encoder_cudagraph_capture_inputs(
                        budget,
                        self.max_batch_size,
                        self.max_frames_per_batch,
                        self.device,
                        self.dtype,
                        path=path,
                    )
                    templates[budget] = {
                        key: (
                            val.detach()
                            if isinstance(val, torch.Tensor) and val.requires_grad
                            else val
                        )
                        for key, val in capture.values.items()
                    }
                self.budget_templates[path] = templates
        self.budget_inputs = (
            self.model
            # pyrefly: ignore[unsafe-overlap]
            if isinstance(self.model, SupportsEncoderBudgetInputs)
            else None
        )
        # How the hook's host tensors reach the device. TorchTPU holds no
        # reference to a non-blocking upload's source, so this blocks unless
        # the runner installs its input staging (`stage_h2d_upload`), which
        # keeps the sources until its next fence.
        self.upload: Callable[[torch.Tensor], torch.Tensor] = self._upload_blocking
        # Whether this config's batches may stay on the host
        # (`enable_host_batches`); whether this step's do, with the fields
        # vLLM keeps on the CPU (see `host_encoder_batches`).
        self.takes_host_batches = False
        self.host_batches = False
        self.keep_on_cpu: Collection[str] = ()
        # Whether outputs are row handles (`runner.mm_encoder_rows`), which
        # the runner decides and reserves HBM for; else vLLM's per-item outputs.
        self.row_handles = False
        # Each warmed budget's output rows: the sources row handles index.
        self.output_rows: dict[int, int] = {}
        # CUDA graph metadata owns CUDA replay buffers. Track XLA warmup
        # separately rather than storing template dicts in that upstream map.
        self.compiled_budgets: dict[str, set[int]] = {
            path: set() for path in self.path_token_budgets
        }

        # We compile the forward pass function using the TPU backend.
        # This acts as our XLA cache. We compile it once, and it will generate
        # separate XLA graphs for each unique budget size passed to it.
        self._compiled_budget_forward = torch.compile(
            self.model.encoder_cudagraph_forward,
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )

        logger.info(
            "[mm_encoder_manager] Initialized XLA path_budgets=%s max_batch_size=%s",
            self.path_token_budgets,
            self.max_batch_size,
        )

    @staticmethod
    def _generate_budgets(
        min_budget: int,
        max_budget: int,
        cap: int | None = None,
    ) -> list[int]:
        """Generate power-of-2 token budgets for static XLA compilation.

        vLLM v0.33.0's ``_generate_budgets``. Upstream now uses a fine grid
        (quarter-octave, then 128-token, then 1/8-octave steps) because its
        CUDA graph captures share one buffer set. On TPU, every budget holds
        its own template buffer and runs a full XLA compile (plus an
        encoder-DP all-gather compile), so keep power-of-2 buckets.

        ``cap`` (``encoder_cudagraph_max_token_budget``, 5120 by default in
        v0.34.0) is accepted for upstream's call signature but ignored: GPU
        runs a batch above the cap eagerly, while on TPU an item above the
        largest budget would run an unbucketed eager forward. Budgets
        therefore span the model's full range, e.g. Kimi-K3's
        ``max_num_batched_tokens``.
        """
        budgets: list[int] = []
        b = min_budget
        while b <= max_budget:
            budgets.append(b)
            b *= 2
        if not budgets or budgets[-1] < max_budget:
            budgets.append(max_budget)
        return budgets

    @staticmethod
    def _item_multiple_budgets(item_tokens: int, max_budget: int) -> list[int]:
        """Keep power-of-2 XLA buckets for fixed-size encoder paths too."""
        return MMEncoderManager._generate_budgets(item_tokens, max_budget)

    def _pixel_h2d_tp_group(self) -> Any | None:
        """Return the TP group for opt-in TP-sharded pixel H2D (`rows_to_device`),
        or None when disabled, encoder-DP is active, or TP <= 1.

        Every check is rank-invariant so all TP ranks take the identical branch.
        """
        if not envs.VLLM_TPU_MM_TP_SHARDED_H2D:
            return None
        if self.use_dp:
            return None
        mm_config = self.vllm_config.model_config.multimodal_config
        if mm_config is not None and mm_config.mm_encoder_tp_mode != "weights":
            return None
        from vllm.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if not model_parallel_is_initialized():
            return None
        tp_group = get_tp_group()
        if tp_group.world_size <= 1:
            return None
        return tp_group

    def _pad_to_template(
        self,
        replay_values: Mapping[str, torch.Tensor | HostRowSlices | None],
        budget: int,
        path: str = "default",
        upload: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Zero-pads dynamic multimodal inputs up to the static budget template;
        host rows reach the device by `upload` (default `self.upload`)."""
        template = self.budget_templates[path][budget]
        padded: dict[str, torch.Tensor] = {}

        for key, tmpl in template.items():
            src = replay_values.get(key)
            if src is None or tmpl is None:
                padded[key] = tmpl
                continue

            if isinstance(src, HostRowSlices):
                tp_group = self._pixel_h2d_tp_group()
                if tp_group is not None:
                    padded[key] = rows_to_device(
                        src, tmpl, upload or self.upload, tp_group=tp_group
                    )
                else:
                    padded[key] = rows_to_device(src, tmpl, upload or self.upload)
                continue

            if not hasattr(src, "shape") or src.ndim == 0:
                # Only scalar values, copy directly to template
                tmpl.copy_(src.to(device=tmpl.device))
                padded[key] = tmpl
                continue

            if src.shape == tmpl.shape:
                # Already perfectly bucket-sized. Detach if needed so the
                # input matches the template's requires_grad=False guard.
                src = src.to(device=tmpl.device)
                padded[key] = src.detach() if src.requires_grad else src
                continue

            padding_logic = self.config.padding_logics.get(
                key, self._copy_padded_buffer
            )
            padding_logic(tmpl, src)
            padded[key] = tmpl

        return padded

    def _upload_blocking(self, host: torch.Tensor) -> torch.Tensor:
        return host.to(self.device)

    @torch.no_grad()
    def _capture_budget_graph(
        self,
        token_budget: int,
        path: str = "default",
        axis_keys: CaptureAxisKeys = (),
    ) -> None:
        """Primes the XLA cache for a specific budget bucket."""
        if axis_keys:
            raise ValueError("TPU encoder budget templates do not support capture axes")
        template = self.budget_templates[path][token_budget]

        # Pass a copy of template so models calling values.pop() don't mutate
        # the stored template.
        try:
            inputs: Mapping[str, torch.Tensor] = template
            if self.budget_inputs is not None:
                # The inputs `_run_budget_graph` builds, from a stand-in that
                # fills the budget. Warm-up waits right after, so uploads block.
                values = self.budget_inputs.prepare_encoder_budget_inputs(
                    None, template, self._upload_blocking
                )
                if not self.takes_host_batches:
                    # Served pixels arrive as vLLM uploads them; the hook's
                    # other values stay where it puts them, as when serving.
                    values = {
                        key: value.joined().to(self.device)
                        if isinstance(value, HostRowSlices)
                        else value
                        for key, value in values.items()
                    }
                inputs = self._pad_to_template(
                    values, token_budget, path=path, upload=self._upload_blocking
                )
            out = self._compiled_budget_forward(dict(inputs), path=path)
            synchronize_tensors(out, wait=True)
            self.output_rows[token_budget] = out.shape[0]
            self.compiled_budgets[path].add(token_budget)
        except Exception as e:
            logger.warning(
                "[mm_encoder_manager] Failed to precompile vision encoder "
                "for budget=%d, path='%s': %s",
                token_budget,
                path,
                e,
            )

    @torch.no_grad()
    def _run_budget_graph(
        self,
        mm_kwargs: dict[str, Any],
        token_budget: int,
        path: str = "default",
        axis_keys: CaptureAxisKeys = (),
        *,
        allow_eager_fallback: bool = True,
    ) -> torch.Tensor | None:
        """Pads actual inputs and runs the compiled XLA graph."""
        if axis_keys:
            raise ValueError("TPU encoder budget templates do not support capture axes")
        num_items = len(self._get_item_specs(mm_kwargs))
        if (
            path not in self.budget_templates
            or token_budget not in self.budget_templates[path]
        ):
            self.graph_misses += num_items
            return None

        # Prepare dynamic inputs. Upstream's replay buffers compile their
        # layout-derived ops for each new item layout; a model with the
        # budget-inputs hook builds them at the template's shapes. The hook
        # gets the path's template, not the path: it serves one-path models.
        if self.budget_inputs is not None:
            values = self.budget_inputs.prepare_encoder_budget_inputs(
                mm_kwargs, self.budget_templates[path][token_budget], self.upload
            )
        else:
            values = self.model.prepare_encoder_cudagraph_replay_buffers(
                mm_kwargs, self.max_batch_size, self.max_frames_per_batch, path=path
            ).values

        # Pad dynamic inputs to strictly match the static budget shape
        padded = self._pad_to_template(values, token_budget, path=path)

        # Run encoder with eager fallback on compilation/execution failure
        try:
            out_tensor = self._compiled_budget_forward(dict(padded), path=path)
            self.graph_hits += num_items
            return out_tensor
        except Exception as e:
            if not allow_eager_fallback:
                raise
            logger.warning(
                "[mm_encoder_manager] Compiled vision encoder forward failed "
                "for budget=%d, path='%s': %s. Falling back to "
                "encoder_eager_forward.",
                token_budget,
                path,
                e,
            )
            self.graph_misses += num_items
            with torch.inference_mode():
                return self.model.encoder_eager_forward(
                    self._eager_inputs(mm_kwargs), path=path
                )

    def _eager_inputs(self, mm_kwargs: dict[str, Any]) -> dict[str, Any]:
        """`mm_kwargs` as `encoder_eager_forward` takes them: a host batch as
        vLLM uploads it."""
        if not self.host_batches:
            return mm_kwargs
        return _to_device(mm_kwargs, self.device, self.keep_on_cpu)

    def enable_host_batches(self) -> str | None:
        """Take batches on the host (`host_encoder_batches`); None if enabled,
        else why this manager keeps per-batch uploads."""
        if self.budget_inputs is None:
            return f"{type(self.model).__name__} has no prepare_encoder_budget_inputs"
        reason = _local_path_reason(self.vllm_config, self.model)
        self.takes_host_batches = reason is None
        return reason

    def own_rows(self, item: EncoderRows) -> EncoderRows:
        """`item` in an output of the smallest warmed size that holds it: its
        batch output if that is the size, else a copy, flushed alone so that
        its program depends on the two sizes only, which warm-up compiles. A
        live item thus keeps that size in HBM, and merges run warmed programs.

        That size is at most twice the item's rows, which bounds the padding
        cached items hold by the encoder cache size (`hbm_reserve_bytes`). An
        item without one (under half the smallest warmed output, or between
        budgets more than double apart) is copied at its own size instead, as
        vLLM keeps it: its copy and merges compile per size, at serving time.
        """
        size = min((n for n in self.output_rows.values() if n >= len(item)), default=0)
        if not size or size > 2 * len(item):
            size = len(item)
        if size == item.source.shape[0]:
            return item
        table = np.zeros(size, dtype=np.int64)
        table[: len(item)] = item.rows
        source = item.source[self.upload(torch.from_numpy(table))]
        synchronize_tensors([source], wait=False)
        return EncoderRows(source, np.arange(len(item)))

    # TODO(https://github.com/vllm-project/vllm/issues/74364):
    # override upstream's scatter step instead of the model's
    # `postprocess_encoder_output` once `EncoderCudaGraphManager` has one.
    def _execute_rows(self, mm_kwargs: dict[str, Any]) -> list[Any]:
        """Upstream's `_execute_local` with outputs as row handles
        (`runner.mm_encoder_rows`), each in an output of its own size
        (`own_rows`): an item does not keep its whole batch output in HBM.
        """

        def to_rows(
            outputs: dict[str, torch.Tensor],
            indices: list[int],
            per_item_out_tokens: list[int],
            dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
            clone: bool = False,
            batch_mm_kwargs: dict[str, Any] | None = None,
        ) -> None:
            output = outputs["default"]
            # A budget graph returns a fresh output per call, so the handles
            # alias no replay buffer (upstream's reason to `clone`).
            handles: Any = EncoderRows(output, np.arange(output.shape[0]))
            items = cast(Any, dest)
            scatter_output_slices(handles, indices, per_item_out_tokens, items)
            for index in indices:
                items[index] = self.own_rows(items[index])

        with override_attribute(self.model, "postprocess_encoder_output", to_rows):
            return super()._execute_local(mm_kwargs)

    def _execute_local(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[torch.Tensor]:
        """Execute locally in item groups that each fit a compiled budget.

        vLLM v0.34.0's ``_execute_local`` replays one budget for the whole
        batch and runs ``encoder_eager_forward`` (an unbucketed XLA shape)
        when the batch exceeds the largest budget or ``max_batch_size``.
        Split the batch, as v0.33.0 did, into groups that fit the largest
        budget of every path. An item above the largest budget gets its own
        group, where ``_execute_group`` chunks videos and runs other items
        eagerly as v0.33.0 did.
        """
        item_specs = self._get_item_specs(mm_kwargs)
        paths = tuple(self.path_token_budgets)
        groups = _group_encoder_items(
            [
                tuple(spec.get_path_output_tokens(path) for path in paths)
                for spec in item_specs
            ],
            tuple(max(self.path_token_budgets[path]) for path in paths),
            self.max_batch_size,
        )
        if len(groups) <= 1:
            return self._execute_group(mm_kwargs, item_specs)
        outputs: dict[int, torch.Tensor] = {}
        for group in groups:
            group_kwargs, _ = self._select_items(mm_kwargs, group)
            group_outputs = self._execute_group(
                group_kwargs, [item_specs[index] for index in group]
            )
            outputs.update(zip(group, group_outputs, strict=True))
        return [outputs[index] for index in range(len(item_specs))]

    def _execute_group(
        self,
        mm_kwargs: dict[str, Any],
        item_specs: list[EncoderItemSpec],
    ) -> list[torch.Tensor]:
        """Execute one item group, temporally chunking videos over max budget."""
        total_tokens = sum(spec.output_tokens for spec in item_specs)
        max_budget = max(self.token_budgets, default=0)
        # When total batch tokens exceed the largest compiled bucket
        # (max_budget), embed_multimodal_chunked temporally splits oversized
        # videos so each call to upstream _execute_local fits in a compiled
        # bucket, avoiding unbucketed eager fallback, XLA recompilation, and
        # VMEM OOM on long videos.
        if total_tokens > max_budget > 0:
            total_patches = sum(spec.input_size for spec in item_specs)
            max_patches = get_video_chunk_patch_size(
                self.vllm_config.model_config,
                default_max_patches=max_budget * total_patches // total_tokens,
            )
            if max_patches > 0:

                def execute_chunk(**chunk: Any) -> list[torch.Tensor]:
                    # A host chunk's budget graph uploads its rows alone
                    # (`rows_to_device`); one past the largest budget (an item
                    # no chunk fits) runs eagerly.
                    if self.host_batches and max_budget < sum(
                        spec.output_tokens for spec in self._get_item_specs(chunk)
                    ):
                        chunk = self._eager_inputs(chunk)
                    return super(MMEncoderManager, self)._execute_local(chunk)

                # The chunker slices the pixels as one tensor, on the host for
                # a host batch.
                return list(
                    embed_multimodal_chunked(
                        execute_chunk, _joined(mm_kwargs), max_patches
                    )
                )
            mm_kwargs = self._eager_inputs(mm_kwargs)
        if self.row_handles:
            return self._execute_rows(mm_kwargs)
        return super()._execute_local(mm_kwargs)

    @torch.no_grad()
    def execute_dp_coordinated(
        self, mm_kwargs: dict[str, Any] | None, input_error: str | None = None
    ) -> list[torch.Tensor]:
        """Run encoding in lockstep across attention-DP engines sharing EP."""
        from vllm.distributed.parallel_state import get_dp_group, get_ep_group

        if tuple(self.path_token_budgets) != ("default",):
            raise ValueError(
                "Coordinated encoding requires a single default encoder path"
            )
        all_tokens: list[int] = []
        assignment: list[int] = []
        images_per_rank: list[int] = []
        tokens: list[int] = []
        batches: list[tuple[list[int], int]] = []
        try:
            if input_error is None and mm_kwargs is not None:
                if self.use_dp:
                    all_tokens = self._get_per_item_out_tokens(mm_kwargs)
                    mm_kwargs, assignment, images_per_rank, _ = self._dp_shard(
                        mm_kwargs, all_tokens
                    )
                specs = self._get_item_specs(mm_kwargs)
                tokens = [spec.output_tokens for spec in specs]
                batches = _pack_encoder_items(
                    [spec.get_path_output_tokens("default") for spec in specs],
                    self.path_token_budgets["default"],
                    self.max_batch_size,
                )
        except (KeyError, TypeError, ValueError) as exc:
            input_error = str(exc)
        group = get_ep_group() if self.use_dp else get_dp_group()
        plans: list[Any] = [None] * group.world_size
        torch.distributed.all_gather_object(
            plans,
            (input_error, [budget for _, budget in batches], sum(tokens)),
            group=group.cpu_group,
        )
        errors = [error for error, _, _ in plans if error is not None]
        if errors:
            raise ValueError(f"Invalid coordinated encoder inputs: {errors}")
        outputs: dict[int, torch.Tensor] = {}
        for step in range(max(len(plan) for _, plan, _ in plans)):
            budget = max(plan[step] if step < len(plan) else 0 for _, plan, _ in plans)
            if step < len(batches):
                assert mm_kwargs is not None
                indices, _ = batches[step]
                kwargs, axis_keys = self._select_items(mm_kwargs, indices)
                output = self._run_budget_graph(
                    kwargs, budget, axis_keys=axis_keys, allow_eager_fallback=False
                )
                assert output is not None
                self.model.postprocess_encoder_output(
                    {"default": output},
                    indices,
                    tokens,
                    outputs,
                    clone=True,
                    batch_mm_kwargs=kwargs,
                )
            else:
                output = self._compiled_budget_forward(
                    dict(self.budget_templates["default"][budget]), path="default"
                )
            synchronize_tensors(output, wait=True)
        local_outputs = [outputs[index] for index in range(len(tokens))]
        if self.use_dp:
            return self._gather_dp_outputs(
                local_outputs,
                all_tokens,
                assignment,
                images_per_rank,
                max(count for _, _, count in plans),
            )
        return local_outputs

    def _dp_gather(
        self,
        local_outputs: list[torch.Tensor],
        per_item_out_tokens: list[int],
        image_rank_assignment: list[int],
        images_per_rank: list[int],
        max_output_tokens_per_rank: int,
    ) -> list[torch.Tensor]:
        """Gather encoder DP outputs at the same point on every TP rank.

        Each rank encodes a different share of the images, and upstream's
        gather leaves its input and output deferred, so ranks can execute the
        all-gather at different points among their collectives.
        ``_gather_dp_outputs`` materializes the input before the all-gather
        and the output right after it.
        """
        return self._gather_dp_outputs(
            local_outputs,
            per_item_out_tokens,
            image_rank_assignment,
            images_per_rank,
            max_output_tokens_per_rank,
        )

    def _gather_dp_outputs(
        self,
        local_outputs: list[torch.Tensor],
        tokens: list[int],
        assignment: list[int],
        images_per_rank: list[int],
        max_tokens: int,
    ) -> list[torch.Tensor]:
        from vllm.distributed.parallel_state import get_tp_group

        # Each new all-gather size compiles on every rank; budgets bound the sizes.
        max_tokens = self._gather_slot_tokens(max_tokens)
        padded = torch.zeros(
            (max_tokens, self.config.out_hidden_size),
            device=self.device,
            dtype=self.dtype,
        )
        offset = 0
        for output in local_outputs:
            padded[offset : offset + len(output)].copy_(output)
            offset += len(output)
        # `padded` is a fresh buffer; empty engines must still materialize output.
        gathered = isolated_collective(
            padded,
            lambda x: get_tp_group().all_gather(x, dim=0),
            copy_input=False,
        )
        outputs: dict[int, torch.Tensor] = {}
        start = 0
        for rank, count in enumerate(images_per_rank):
            offset = rank * max_tokens
            for index in assignment[start : start + count]:
                outputs[index] = gathered[offset : offset + tokens[index]]
                offset += tokens[index]
            start += count
        return [outputs[index] for index in range(len(tokens))]

    def _gather_slot_tokens(self, max_tokens: int) -> int:
        """Per-rank slot size of the encoder-DP all-gather for `max_tokens`.

        The smallest token budget that fits, or, past the largest budget (one
        rank encoding several large items), the next multiple of it. Startup
        warms multiples up to ``max_step_tokens`` via
        ``precompile_vision_encoder``; any larger unscheduled multiple compiles
        on first use.
        """
        budget = self._find_smallest_fitting_budget_given_tokens(max_tokens)
        if budget is not None:
            return budget
        return align_to(max_tokens, self.token_budgets[-1])

    def precompile_vision_encoder(self, max_step_tokens: int = 0) -> None:
        """Prime the XLA compilation cache for all configured token budgets.

        Under encoder data parallelism, also warms the all-gather for every
        token budget and, when ``max_step_tokens`` exceeds the largest budget,
        each reachable multiple of the largest budget up to ``max_step_tokens``.
        """
        for path, templates in self.budget_templates.items():
            for budget in templates:
                self._capture_budget_graph(budget, path=path)
        if self.use_dp:
            largest = self.token_budgets[-1]
            slots = list(self.token_budgets)
            if max_step_tokens > largest:
                slots.extend(
                    range(
                        2 * largest,
                        align_to(max_step_tokens, largest) + 1,
                        largest,
                    )
                )
            for slot in slots:
                self._gather_dp_outputs([], [], [], [], slot)


def maybe_create_mm_encoder_manager(
    vllm_config: VllmConfig,
    device: torch.device,
    vllm_model: torch.nn.Module,
) -> MMEncoderManager | None:
    """Create an MMEncoderManager instance if enabled and supported.

    Args:
        vllm_config: The global vLLM configuration object.
        device: Target torch device (TPU) for model execution.
        vllm_model: The underlying multimodal model module.

    Returns:
        An initialized ``MMEncoderManager`` if encoder compilation is enabled
        (``cudagraph_mm_encoder=True``) and supported by the model (implements
        ``SupportsEncoderCudaGraph``). Returns ``None`` otherwise, in which case
        the runner falls back to the eager multimodal path
        (``model.embed_multimodal(**mm_kwargs)``) without budget padding.
    """
    reason = encoder_replay_reason(vllm_config, vllm_model)
    if reason is None:
        return MMEncoderManager(vllm_config, device, vllm_model)
    if vllm_config.compilation_config.cudagraph_mm_encoder:
        logger.info("Multimodal encoder runs eagerly: %s.", reason)
    return None


def encoder_replay_reason(vllm_config: VllmConfig, model: Any) -> str | None:
    """Why `model` encodes eagerly, without an `MMEncoderManager`; None if it
    replays budget graphs."""
    if not vllm_config.compilation_config.cudagraph_mm_encoder:
        return "cudagraph_mm_encoder is off"
    # Upstream keeps the flag under enforce_eager; capture_model then returns
    # before it builds a manager.
    if vllm_config.model_config.enforce_eager:
        return "enforce_eager is set"
    if not supports_encoder_cudagraph(model):
        return "the model has no encoder replay"
    config = model.get_encoder_cudagraph_config()
    if config.capture_axes:
        return "the encoder has capture axes"
    # With every replayed modality disabled (--limit-mm-per-prompt 0 or
    # --language-model-only), the model may not have built that encoder.
    mm_config = vllm_config.model_config.get_multimodal_config()
    if all(mm_config.get_limit_per_prompt(m) == 0 for m in config.modalities):
        return f"its modalities {config.modalities} are disabled"
    return None


def encodes_data_parallel(vllm_config: VllmConfig, model: Any) -> bool:
    """Whether the encoder splits a batch's items over the TP ranks: upstream's
    `use_dp`, unless the model sets a bool `use_data_parallel`."""
    use_dp = getattr(model, "use_data_parallel", None)
    if not isinstance(use_dp, bool):
        if use_dp is not None:
            logger.warning_once("Ignoring non-boolean use_data_parallel=%r", use_dp)
        mm_config = vllm_config.model_config.multimodal_config
        use_dp = mm_config is not None and mm_config.mm_encoder_tp_mode == "data"
    return use_dp and vllm_config.parallel_config.tensor_parallel_size > 1


def _local_path_reason(vllm_config: VllmConfig, model: Any) -> str | None:
    """Why the encoder's batches do not all run one local path, or None."""
    paths = tuple(model.get_encoder_cudagraph_config().paths)
    if paths != ("default",) or encodes_data_parallel(vllm_config, model):
        return "it has several encoder paths or encodes data-parallel"
    return None


def row_handles_reason(vllm_config: VllmConfig, model: Any) -> str | None:
    """Why the encoder's outputs stay vLLM's per-item tensors, or None if they
    can be row handles (`runner.mm_encoder_rows`).

    The config and the loaded model decide it, so profiling reserves their HBM
    (`mm_encoder_rows.hbm_reserve_bytes`) before a manager exists.
    """
    reason = encoder_replay_reason(vllm_config, model)
    if reason is not None:
        return reason
    postprocess = type(model).postprocess_encoder_output
    if postprocess is not SupportsEncoderCudaGraph.postprocess_encoder_output:
        return f"the model post-processes encoder outputs ({postprocess.__qualname__})"
    # pyrefly: ignore[unsafe-overlap]
    if not isinstance(model, SupportsEncoderBudgetInputs):
        return "not every encoder output comes from the budget graphs"
    return _local_path_reason(vllm_config, model)
