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
"""Qwen3-VL processor patch that skips the HF text vLLM tokenizes and drops."""

from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.qwen3_vl_patch import _has_qwen3_vl_vision

if TYPE_CHECKING:
    from vllm.config import ModelConfig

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
