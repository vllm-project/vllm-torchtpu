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
"""Qwen3-VL patches.

- Processor: skip the HF text vLLM tokenizes and drops.
- Encoder: build the vision tower's inputs at the encoder budget's shapes
  (`SupportsEncoderBudgetInputs`), and leave a host batch's selected pixels on
  the host as `HostRowSlices`.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.qwen3_vl_patch import _has_qwen3_vl_vision

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_torchtpu.runner.mm_encoder_manager import HostRowSlices

logger = init_logger(__name__)


# Set while this thread runs Qwen3-VL's `_apply_hf_processor_main`.
_qwen3_vl_hf_main = threading.local()


def maybe_patch_qwen3_vl_hf_text(
    model_config: ModelConfig | None = None,
) -> bool | None:
    """Process Qwen3-VL images and videos without the HF text vLLM drops.

    vLLM's Qwen3-VL processor hands the HF processor text, which HF expands to
    one token per merged patch and tokenizes. vLLM discards those ids, and the
    image and video fields come from the image and video processors alone.

    - Images: the dummy prompt, one placeholder per item, is skipped, as the
      renderer has tokenized the real prompt. This takes the HF step of
      Cosmos3-Super's 3-image request (5841 image tokens) from 30 to 19 ms. A
      request with a video keeps it, as Qwen3-VL's processor reads `input_ids`
      back from that call.
    - Videos: each video's call drops its text
      ``<|vision_start|><|video_pad|><|vision_end|>``, as vLLM builds the
      video's tokens itself (`get_video_repl`). This takes the HF step of
      Cosmos3-Super's 9360-patch video from 10.8 to 7.5 ms. The call is told
      apart by its `videos`, which upstream pops from the data of its other
      call.

    Both apply only to an HF processor whose call is `ProcessorMixin.__call__`,
    as that call reads the text for the tokenizer alone.

    TODO(https://github.com/vllm-project/vllm/issues/74355):
    delete this patch once vLLM's Qwen3-VL processor no longer passes the
    dummy prompt or each video's text to HF.
    """
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from transformers.processing_utils import ProcessorMixin
    from vllm.model_executor.models import qwen3_vl
    from vllm.multimodal.processing import context

    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    if not getattr(processor_cls, "_tpu_image_hf_text_skipped", False):
        upstream = processor_cls._get_hf_mm_text

        @functools.wraps(upstream)
        def _get_hf_mm_text(self, mm_counts):
            hf_call = type(self.info.get_hf_processor()).__call__
            if mm_counts.get("video", 0) or hf_call is not ProcessorMixin.__call__:
                return upstream(self, mm_counts)
            return None

        # Qwen3-VL narrows the base method's `str | None`, which its caller takes.
        # pyrefly: ignore[bad-assignment]
        processor_cls._get_hf_mm_text = _get_hf_mm_text
        processor_cls._tpu_image_hf_text_skipped = True
        logger.info("Applied TPU patch: Qwen3-VL images skip the HF dummy prompt.")

    if not getattr(processor_cls, "_tpu_video_hf_text_skipped", False):
        upstream_main = processor_cls._apply_hf_processor_main
        upstream_call = context.InputProcessingContext.call_hf_processor

        @functools.wraps(upstream_main)
        def _apply_hf_processor_main(self, mm_items, hf_kwargs):
            outer = getattr(_qwen3_vl_hf_main, "active", False)
            _qwen3_vl_hf_main.active = True
            try:
                return upstream_main(self, mm_items, hf_kwargs)
            finally:
                _qwen3_vl_hf_main.active = outer

        @functools.wraps(upstream_call)
        def call_hf_processor(self, hf_processor, data, *args, **kwargs):
            if (
                getattr(_qwen3_vl_hf_main, "active", False)
                and "videos" in data
                and type(hf_processor).__call__ is ProcessorMixin.__call__
            ):
                data = {k: v for k, v in data.items() if k != "text"}
            return upstream_call(self, hf_processor, data, *args, **kwargs)

        processor_cls._apply_hf_processor_main = _apply_hf_processor_main
        context.InputProcessingContext.call_hf_processor = call_hf_processor
        processor_cls._tpu_video_hf_text_skipped = True
        logger.info("Applied TPU patch: Qwen3-VL videos skip the HF text vLLM drops.")
    return None


@functools.lru_cache(maxsize=1024)
def _bilinear_tables(
    h: int, w: int, num_grid_per_side: int, merge: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """The bilinear corner indices and weights of an h x w grid, `[4, h * w]`
    each, in spatial-merge order.

    Adapted from vLLM 0.34.0 `qwen3_vl.pos_embed_interpolate_native`:
    - built on the host, cached per grid;
    - returns the indices and weights, not their weighted sum, which the
      device takes at the budget's shape (`_prepare_encoder_budget_inputs`).
    """
    h_idxs = torch.linspace(0, num_grid_per_side - 1, h, dtype=torch.float32)
    w_idxs = torch.linspace(0, num_grid_per_side - 1, w, dtype=torch.float32)
    h_floor, w_floor = h_idxs.to(torch.long), w_idxs.to(torch.long)
    h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
    w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)
    dh_grid, dw_grid = torch.meshgrid(h_idxs - h_floor, w_idxs - w_floor, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")
    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1 - dh_grid - w01
    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    indices = h_grid * num_grid_per_side + w_grid
    weights = torch.stack([w00, w01, w10, w11]).to(dtype)

    def merge_order(x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(4, h // merge, merge, w // merge, merge)
        return x.permute(0, 1, 3, 2, 4).reshape(4, -1)

    return merge_order(indices), merge_order(weights)


def _budget_rotary_cos_sin(
    rotary: Any,
    pos_ids: torch.Tensor,
    active_rows: int,
    max_grid_size: int,
    upload: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded `(rotary_pos_emb_cos, rotary_pos_emb_sin)` for a budget.

    With in-graph RoPE enabled, evaluates only `max_grid_size` rows on CPU,
    gathers `pos_ids[:active_rows]` into zero-padded host buffers, and transfers
    both via the staged `upload` callback (avoiding an 8,192-row table build
    and blocking `.to(device)` copies). With a precomputed device table, keeps
    a constant table length (`cos_sin_cache.shape[0]` when it is a `Tensor`,
    else `max_grid_size`) so device gather ops compile once per budget rather
    than per image layout.
    """
    rows = pos_ids.shape[0]
    spec = getattr(rotary, "_in_graph_spec", None)
    if spec is not None:
        from vllm_torchtpu.rope_in_graph import (
            InGraphCosSinCache,
            eval_spec_cos_sin,
        )

        cache = getattr(rotary, "cos_sin_cache", None)
        target_dtype = (
            cache.dtype if isinstance(cache, InGraphCosSinCache) else spec.cache_dtype
        )
        rot_cos = torch.zeros(rows, spec.rotary_dim, dtype=target_dtype)
        rot_sin = torch.zeros(rows, spec.rotary_dim, dtype=target_dtype)
        if active_rows > 0:
            positions = torch.arange(max_grid_size, dtype=torch.int32)
            cos_table, sin_table = eval_spec_cos_sin(
                spec, positions, target_dtype
            ).chunk(2, dim=-1)
            active_pos = pos_ids[:active_rows]
            rot_cos[:active_rows] = cos_table[active_pos].flatten(1)
            rot_sin[:active_rows] = sin_table[active_pos].flatten(1)
        return upload(rot_cos), upload(rot_sin)

    cache = getattr(rotary, "cos_sin_cache", None)
    table_len = cache.shape[0] if isinstance(cache, torch.Tensor) else max_grid_size
    cos, sin = rotary.get_cos_sin(table_len)
    padded_pos_ids = pos_ids.clone()
    # Padding rows read the zero row appended to the rotary tables below.
    padded_pos_ids[active_rows:] = cos.shape[0]
    dev_pos_ids = upload(padded_pos_ids)
    return (
        torch.nn.functional.pad(cos, (0, 0, 0, 1))[dev_pos_ids].flatten(1),
        torch.nn.functional.pad(sin, (0, 0, 0, 1))[dev_pos_ids].flatten(1),
    )


def _prepare_encoder_budget_inputs(
    self,
    mm_kwargs: dict | None,
    template: dict[str, torch.Tensor],
    upload: Callable[[torch.Tensor], torch.Tensor],
) -> dict[str, torch.Tensor | HostRowSlices | None]:
    """`SupportsEncoderBudgetInputs.prepare_encoder_budget_inputs` for Qwen3-VL.

    Adapted from vLLM 0.34.0 `Qwen3_VisionTransformer.prepare_encoder_metadata`,
    whose eager device ops take each item's grid shape, so every new layout
    compiles them:
    - corner indices, bilinear weights and rotary ids are built on the host,
      padded to the template's rows (padding rows come out zero), so the
      device gathers and sums at the budget's shape only;
    - `cu_seqlens` is padded to the template's sequence count for images too,
      so images and videos run one program per budget;
    - pixels pass through: on the device, or as host `HostRowSlices`
      (`_select_encoder_items`) for the manager to upload.
    """
    # Not at module top: this module loads at platform activation, before
    # vLLM's layers can import (docs/developers_guide/tpu_patch_mechanism.md).
    from vllm.model_executor.layers.attention.mm_encoder_attention import (
        MMEncoderAttention,
    )

    from vllm_torchtpu.runner.mm_encoder_manager import HostRowSlices

    visual = self.visual
    merge = visual.spatial_merge_size
    template_embeds = template["pos_embeds"]
    rows = template_embeds.shape[0]
    if mm_kwargs is None:
        side = int(rows**0.5) // merge * merge
        grid = [(1, side, side)]
        # Served pixels have the template's dtype: uint8 when the device
        # normalizes them (`mm_device_do_normalize`).
        stand_in = template["pixel_values"]
        pixels = HostRowSlices((torch.zeros(stand_in.shape, dtype=stand_in.dtype),))
    else:
        grid = [
            tuple(int(v) for v in g) for g in self._get_grid_thw_by_modality(mm_kwargs)
        ]
        pixels = self._get_pixel_values_by_modality(mm_kwargs)

    max_grid_size = max((max(h, w) for _, h, w in grid), default=0)
    corners = torch.zeros(4, rows, dtype=torch.long)
    weights = torch.zeros(4, rows, dtype=visual.dtype)
    pos_ids = torch.zeros((rows, 2), dtype=torch.long)
    start = 0
    for t, h, w in grid:
        item_corners, item_weights = _bilinear_tables(
            h, w, visual.num_grid_per_side, merge, visual.dtype
        )
        item_pos_ids = visual.rot_pos_ids(h, w, merge)
        for _ in range(t):
            end = start + h * w
            corners[:, start:end] = item_corners
            weights[:, start:end] = item_weights
            pos_ids[start:end] = item_pos_ids
            start = end

    embeds = visual.pos_embed.weight[upload(corners)]
    embeds *= upload(weights).unsqueeze(-1)
    rotary_cos, rotary_sin = _budget_rotary_cos_sin(
        visual.rotary_pos_emb, pos_ids, start, max_grid_size, upload
    )
    values: dict[str, torch.Tensor | HostRowSlices | None] = {
        "pixel_values": pixels,
        "pos_embeds": embeds.sum(dim=0).to(template_embeds.dtype),
        "rotary_pos_emb_cos": rotary_cos,
        "rotary_pos_emb_sin": rotary_sin,
    }

    grid_np = np.array(grid, dtype=np.int32)
    cu_seqlens = np.repeat(grid_np[:, 1] * grid_np[:, 2], grid_np[:, 0]).cumsum(
        dtype=np.int32
    )
    cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])
    pad_to = template["cu_seqlens"].shape[0] - 1
    if len(cu_seqlens) - 1 < pad_to:
        cu_seqlens = np.concatenate(
            [
                cu_seqlens,
                np.full(pad_to - len(cu_seqlens) + 1, cu_seqlens[-1], np.int32),
            ]
        )
    # Built on the host, so that `upload` holds their sources.
    backend, host = visual.attn_backend, torch.device("cpu")
    sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
        backend, cu_seqlens, host
    )
    values["sequence_lengths"] = (
        None if sequence_lengths is None else upload(sequence_lengths)
    )
    values["max_seqlen"] = torch.tensor(
        MMEncoderAttention.compute_max_seqlen(backend, cu_seqlens), dtype=torch.int32
    )
    values["cu_seqlens"] = upload(
        MMEncoderAttention.maybe_recompute_cu_seqlens(
            backend,
            cu_seqlens,
            visual.hidden_size,
            visual.tp_size,
            host,
            fp8_padded_hidden_size=visual.fp8_padded_hidden_size,
        )
    )
    return values


def _select_encoder_items(upstream):
    """Qwen3-VL's item selection, leaving host pixels as `HostRowSlices`.

    Upstream concatenates the selected items' pixels, on host batches a
    one-thread copy; the manager uploads the slices in chunks of the budget
    without one.
    """
    from vllm_torchtpu.runner.mm_encoder_manager import HostRowSlices

    @functools.wraps(upstream)
    def select(self, mm_kwargs, indices):
        pixel_values = self._get_pixel_values_by_modality(mm_kwargs)
        if not isinstance(pixel_values, HostRowSlices) and (
            not indices or not pixel_values.is_cpu
        ):
            return upstream(self, mm_kwargs, indices)
        grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
        if isinstance(pixel_values, HostRowSlices):
            # A group of a split host batch (`MMEncoderManager._execute_local`).
            parts = pixel_values.parts
        else:
            offsets = np.cumsum([0] + [t * h * w for t, h, w in grid_thw])
            parts = tuple(
                pixel_values[offsets[i] : offsets[i + 1]] for i in range(len(grid_thw))
            )
        modality = self.get_input_modality(mm_kwargs)
        key = "pixel_values" if modality == "image" else "pixel_values_videos"
        selected = tuple(parts[i] for i in indices)
        return {
            # An empty selection is upstream's: an empty slice of the pixels.
            key: HostRowSlices(selected) if selected else parts[0][:0],
            f"{modality}_grid_thw": [grid_thw[i] for i in indices],
        }

    return select


def _finish_warmup_merge(self, num_tokens: int) -> None:
    """Read the deepstack inputs the merge staged, as the forward does (which
    compiles the read at this token bucket), then clear them, or the next
    forward would add them."""
    from vllm_torchtpu.utils import synchronize_tensors

    try:
        staged = self._get_deepstack_input_embeds(num_tokens)
        if staged is not None:
            synchronize_tensors(list(staged.tensors.values()))
    finally:
        self._clear_deepstack_input_embeds(num_tokens)


# TODO(https://github.com/vllm-project/vllm/issues/74364):
# delete this patch once vLLM's encoder replay builds Qwen3-VL's encoder
# metadata at the budget's shapes.
def maybe_patch_qwen3_vl_budget_inputs(
    model_config: ModelConfig | None = None,
) -> bool | None:
    """Make Qwen3-VL `SupportsEncoderBudgetInputs` and
    `SupportsFinishWarmupMerge`, with host-batch item selection.
    """
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from vllm.model_executor.models import qwen3_vl

    model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
    # Not `issubclass` on the Protocol: ABCMeta caches its first answer.
    if not hasattr(model_cls, "prepare_encoder_budget_inputs"):
        model_cls.prepare_encoder_budget_inputs = _prepare_encoder_budget_inputs
        model_cls.finish_warmup_merge = _finish_warmup_merge
        model_cls.select_encoder_cudagraph_items = _select_encoder_items(
            model_cls.select_encoder_cudagraph_items
        )
        logger.info(
            "Applied TPU patch: Qwen3-VL builds encoder inputs at budget shapes."
        )
    return None
