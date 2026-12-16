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
from typing import Any, Protocol, cast, runtime_checkable

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    SupportsEncoderCudaGraph,
    supports_encoder_cudagraph,
)
from vllm.v1.worker.encoder_cudagraph import (
    CaptureAxisKeys,
    EncoderCudaGraphManager,
)
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_torchtpu.distributed.collectives import isolated_collective
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.mm_video_chunking import (
    embed_multimodal_chunked,
    get_video_chunk_patch_size,
)
from vllm_torchtpu.utils import align_to, dp_engines_in_lockstep, synchronize_tensors

logger = init_logger(__name__)


@runtime_checkable
class SupportsAudioEncoderWarmup(Protocol):
    """Capability of a model whose audio encoder runs bucketed shapes, which
    the runner's warmup compiles before serving."""

    def precompile_audio_encoder(self, max_step_tokens: int) -> None:
        """Run every audio shape reachable within ``max_step_tokens``."""
        ...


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
           budget (a model with capture axes builds them per axis key, on first
           use) and compiles the model's ``encoder_cudagraph_forward`` via
           ``torch.compile(backend="tpu", fullgraph=True, dynamic=False)``.
        2. Warmup: During ``capture_model()``, ``precompile_vision_encoder()``
           runs a dummy forward pass for every budget in ``self.token_budgets``
           (for a model with capture axes, for each axis key and the budgets
           its batches reach) to prime the XLA binary cache before serving
           traffic begins.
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
        # A model with capture axes has a graph per budget and axis keys (one
        # key per axis), so its templates are per (path, axis keys), each
        # budget's built on first use. `budget_templates[path]` points at one
        # set while a graph of it is captured or replayed.
        self.axis_templates: dict[
            tuple[str, CaptureAxisKeys], dict[int, dict[str, torch.Tensor]]
        ] = {}

        encoder_use_dp = getattr(vllm_model, "use_data_parallel", None)
        if isinstance(encoder_use_dp, bool):
            tp_size = vllm_config.parallel_config.tensor_parallel_size
            self.use_dp = encoder_use_dp and tp_size > 1
        elif encoder_use_dp is not None:
            logger.warning("Ignoring non-boolean use_data_parallel=%r", encoder_use_dp)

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
                    if budget <= 0 or self._capture_axes:
                        continue
                    templates[budget] = self._budget_template(budget, path)
                self.budget_templates[path] = templates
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

    @torch.no_grad()
    def _budget_template(
        self, token_budget: int, path: str, axis_keys: CaptureAxisKeys = ()
    ) -> dict[str, torch.Tensor]:
        """The model's capture inputs for one budget graph, detached."""
        capture = self.model.prepare_encoder_cudagraph_capture_inputs(
            token_budget,
            self.max_batch_size,
            self.max_frames_per_batch,
            self.device,
            self.dtype,
            path=path,
            # The protocol's optional axis keys, given only to models with
            # capture axes.
            **({"axis_keys": axis_keys} if axis_keys else {}),
        )
        return {
            key: (
                val.detach()
                if isinstance(val, torch.Tensor) and val.requires_grad
                else val
            )
            for key, val in capture.values.items()
        }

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

    def _pad_to_template(
        self,
        replay_values: dict[str, torch.Tensor | None],
        budget: int,
        path: str = "default",
    ) -> dict[str, torch.Tensor]:
        """Zero-pads dynamic multimodal inputs up to the static budget template."""
        template = self.budget_templates[path][budget]
        padded: dict[str, torch.Tensor] = {}

        for key, tmpl in template.items():
            src = replay_values.get(key)
            if src is None or tmpl is None:
                padded[key] = tmpl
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

    @torch.no_grad()
    def _capture_budget_graph(
        self,
        token_budget: int,
        path: str = "default",
        axis_keys: CaptureAxisKeys = (),
    ) -> None:
        """Primes the XLA cache for a specific budget bucket."""
        outer: dict[int, dict[str, torch.Tensor]] | None = None
        had_template = False
        if axis_keys:
            had_template = token_budget in self.axis_templates.get(
                (path, axis_keys), {}
            )
        try:
            if axis_keys:
                # Inside the try: a template that fails to build is skipped
                # like a failed compile.
                outer = self._swap_axis_templates(path, token_budget, axis_keys)
            template = self.budget_templates[path][token_budget]
            # Pass a copy of template so models calling values.pop() don't mutate
            # the stored template.
            out = self._compiled_budget_forward(dict(template), path=path)
            synchronize_tensors(out, wait=True)
            self.compiled_budgets[path].add(token_budget)
        except Exception as e:
            if axis_keys and not had_template:
                self.axis_templates.get((path, axis_keys), {}).pop(token_budget, None)
            if axis_keys:
                logger.warning(
                    "[mm_encoder_manager] Failed to precompile vision encoder "
                    "for budget=%d, path='%s', axis_keys=%s: %s",
                    token_budget,
                    path,
                    axis_keys,
                    e,
                )
            else:
                logger.warning(
                    "[mm_encoder_manager] Failed to precompile vision encoder "
                    "for budget=%d, path='%s': %s",
                    token_budget,
                    path,
                    e,
                )
        finally:
            if outer is not None:
                self.budget_templates[path] = outer

    def _swap_axis_templates(
        self,
        path: str,
        token_budget: int,
        axis_keys: CaptureAxisKeys,
        serving: bool = False,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Point `budget_templates[path]` at the templates of `axis_keys`, and
        return the ones it pointed at. A budget's template is built on first
        use, which while `serving` means its graph compiles now."""
        templates = self.axis_templates.get((path, axis_keys), {})
        configured = token_budget > 0 and token_budget in self.path_token_budgets.get(
            path, ()
        )
        if configured and token_budget not in templates:
            if serving:
                logger.warning(
                    "[mm_encoder_manager] Compiling budget=%d path='%s' "
                    "axis_keys=%s while serving: warm-up skipped it",
                    token_budget,
                    path,
                    axis_keys,
                )
            templates[token_budget] = self._budget_template(
                token_budget, path, axis_keys
            )
            self.axis_templates[path, axis_keys] = templates
        outer = self.budget_templates.get(path, {})
        self.budget_templates[path] = templates
        return outer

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
        if not self._capture_axes:
            return self._replay_budget_graph(
                mm_kwargs, token_budget, path, allow_eager_fallback
            )
        if not axis_keys:
            # Upstream's `_select_items` reads every batch's keys from the
            # model's `select_encoder_cudagraph_items`, on one group or many.
            raise ValueError(
                "[mm_encoder_manager] A batch of a model with encoder capture "
                "axes has no encoder_cudagraph_axis_keys"
            )
        outer = self._swap_axis_templates(path, token_budget, axis_keys, serving=True)
        try:
            # Post-processing slices each item's rows as its item spec counts
            # them, which the graph keeps but a capture-axes model's eager
            # forward need not (Gemma 4's drops padding rows), so a failed
            # replay raises instead of falling back.
            return self._replay_budget_graph(
                mm_kwargs, token_budget, path, allow_eager_fallback=False
            )
        finally:
            self.budget_templates[path] = outer

    def _replay_budget_graph(
        self,
        mm_kwargs: dict[str, Any],
        token_budget: int,
        path: str,
        allow_eager_fallback: bool,
    ) -> torch.Tensor | None:
        """Replay `budget_templates[path]`'s graph for `token_budget`."""
        num_items = len(self._get_item_specs(mm_kwargs))
        if (
            path not in self.budget_templates
            or token_budget not in self.budget_templates[path]
        ):
            self.graph_misses += num_items
            return None

        # Prepare dynamic inputs
        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, self.max_batch_size, self.max_frames_per_batch, path=path
        )

        # Pad dynamic inputs to strictly match the static budget shape
        padded = self._pad_to_template(replay.values, token_budget, path=path)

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
                return self.model.encoder_eager_forward(mm_kwargs, path=path)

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
                return list(
                    embed_multimodal_chunked(
                        lambda **kw: super(MMEncoderManager, self)._execute_local(kw),
                        mm_kwargs,
                        max_patches,
                    )
                )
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
        if self._capture_axes:
            # Lockstep ranks would also have to agree on each step's axis keys.
            raise NotImplementedError(
                "Coordinated encoding does not support encoder capture axes yet"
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
        """Prime the XLA compilation cache for all configured token budgets,
        or, for a model with capture axes, for the graphs
        ``_axis_warmup_plan`` lists.

        Under encoder data parallelism, also warms the all-gather for every
        token budget and, when ``max_step_tokens`` exceeds the largest budget,
        each reachable multiple of the largest budget up to ``max_step_tokens``.
        """
        for path, templates in self.budget_templates.items():
            for budget in templates:
                self._capture_budget_graph(budget, path=path)
        axis_plan = self._axis_warmup_plan()
        if axis_plan:
            logger.info(
                "[mm_encoder_manager] Warming up (budget, axis_keys) graphs %s",
                [(budget, axis_keys) for _, budget, axis_keys in axis_plan],
            )
        for path, budget, axis_keys in axis_plan:
            self._capture_budget_graph(budget, path=path, axis_keys=axis_keys)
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

    def _axis_warmup_plan(self) -> list[tuple[str, int, CaptureAxisKeys]]:
        """The (path, budget, axis keys) graphs to warm up for capture axes.

        Every positive budget for every combination of axis keys, except for
        a single integer axis key, which is taken as the tokens per row (an
        image or a video frame, as in Gemma 4): it gets only the budgets that
        batches of 1 to max(max_batch_size, max_frames_per_batch) rows fit
        in, since more rows overflow the model's templates. A graph left out
        compiles on first use, so a model whose single integer key means
        something else still serves correctly. At vLLM v0.34.0 the models
        with capture axes are Gemma 4 (soft tokens per row) and MiniCPM-V
        (patch-grid tuples, which warm every budget).
        """
        if not self._capture_axes:
            return []
        combinations: list[CaptureAxisKeys] = [()]
        for axis in self._capture_axes:
            combinations = [keys + (key,) for keys in combinations for key in axis]
        max_rows = max(self.max_batch_size, self.max_frames_per_batch)
        plan: list[tuple[str, int, CaptureAxisKeys]] = []
        for path, budgets in self.path_token_budgets.items():
            min_positive = min((b for b in budgets if b > 0), default=0)
            for axis_keys in combinations:
                row_tokens = axis_keys[0] if len(axis_keys) == 1 else None
                reached: set[int | None] = set(budgets)
                if (
                    isinstance(row_tokens, int)
                    and not isinstance(row_tokens, bool)
                    and row_tokens >= min_positive > 0
                ):
                    reached = {
                        self._find_smallest_fitting_budget_given_tokens(
                            rows * row_tokens, budgets
                        )
                        for rows in range(1, max_rows + 1)
                    }
                plan += [
                    (path, budget, axis_keys)
                    for budget in budgets
                    if budget > 0 and budget in reached
                ]
        return plan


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
    if not vllm_config.compilation_config.cudagraph_mm_encoder:
        return None
    if not supports_encoder_cudagraph(vllm_model):
        return None
    config = vllm_model.get_encoder_cudagraph_config()
    # With every replayed modality disabled (--limit-mm-per-prompt 0 or
    # --language-model-only), the model may not have built that encoder.
    mm_config = vllm_config.model_config.get_multimodal_config()
    if all(mm_config.get_limit_per_prompt(m) == 0 for m in config.modalities):
        logger.info(
            "No encoder replay: its modalities %s are disabled.", config.modalities
        )
        return None
    if config.capture_axes and dp_engines_in_lockstep(vllm_config.parallel_config):
        logger.warning(
            "No encoder replay: coordinated attention DP with EP does not "
            "support encoder capture axes yet, so this model's image and video "
            "requests fail under this parallel config."
        )
        return None
    return MMEncoderManager(vllm_config, device, vllm_model)
