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
"""Model-specific patches and PyTorch XLA op overrides for Qwen3-VL on TPU."""

import contextlib
import functools
import inspect
import sys
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig
else:
    ModelConfig = None

logger = init_logger(__name__)

_qwen3_vl_torch_ops_depth = 0
_orig_torch_ops: dict = {}
_torch_ops_lock = threading.RLock()


def _is_qwen3_vl_model(model_config: Optional["ModelConfig"]) -> bool:
    """Check if the provided ModelConfig corresponds to a Qwen3-VL model."""
    if model_config is None:
        return False
    hf_config = model_config.hf_config
    if hf_config is not None:
        model_type = getattr(hf_config, "model_type", "")
        if model_type and "qwen3_vl" in str(model_type).lower():
            return True
        architectures = getattr(hf_config, "architectures", [])
        if any("qwen3vl" in str(arch).lower() for arch in architectures):
            return True
    model_name = str(getattr(model_config, "model", "")).lower()
    return "qwen3-vl" in model_name or "qwen3vl" in model_name


def _patched_masked_scatter_(
    self: torch.Tensor, mask: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    if self.device.type == "tpu":
        mask_bool = mask.bool().expand_as(self)
        flat_self = self.reshape(-1)
        flat_mask = mask_bool.reshape(-1)
        flat_source = source.reshape(-1)
        indices = torch.nonzero(flat_mask, as_tuple=True)[0]
        num_indices = indices.numel()
        if flat_source.numel() < num_indices:
            raise RuntimeError(
                f"Number of source elements ({flat_source.numel()}) is less than "
                f"number of selected elements in mask ({num_indices})"
            )
        res = flat_self.clone()
        res[indices] = flat_source[:num_indices].to(
            dtype=self.dtype, device=self.device
        )
        self.copy_(res.reshape(self.shape))
        return self
    orig_fn = _orig_torch_ops.get(
        "tensor_masked_scatter_", torch.Tensor.masked_scatter_
    )
    return orig_fn(self, mask, source)


def _patched_masked_scatter(
    input: torch.Tensor, mask: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    if isinstance(input, torch.Tensor) and input.device.type == "tpu":
        broadcast_input, broadcast_mask = torch.broadcast_tensors(input, mask)
        mask_bool = broadcast_mask.bool()
        flat_input = broadcast_input.reshape(-1)
        flat_mask = mask_bool.reshape(-1)
        flat_source = source.reshape(-1)
        indices = torch.nonzero(flat_mask, as_tuple=True)[0]
        num_indices = indices.numel()
        if flat_source.numel() < num_indices:
            raise RuntimeError(
                f"Number of source elements ({flat_source.numel()}) is less than "
                f"number of selected elements in mask ({num_indices})"
            )
        res = flat_input.clone()
        res[indices] = flat_source[:num_indices].to(
            dtype=input.dtype, device=input.device
        )
        return res.reshape(broadcast_input.shape)
    orig_fn = _orig_torch_ops.get("masked_scatter", torch.masked_scatter)
    return orig_fn(input, mask, source)


def _patched_repeat_interleave(
    input: torch.Tensor,
    repeats: torch.Tensor | int,
    dim: int | None = None,
    output_size: int | None = None,
) -> torch.Tensor:
    if (
        isinstance(input, torch.Tensor)
        and input.device.type == "tpu"
        and input.dtype in (torch.int64, torch.int32, torch.int16, torch.bool)
    ):
        input_cpu = input.cpu()
        repeats_cpu = repeats.cpu() if isinstance(repeats, torch.Tensor) else repeats
        orig_fn = _orig_torch_ops.get("repeat_interleave", torch.repeat_interleave)
        res_cpu = orig_fn(input_cpu, repeats_cpu, dim=dim, output_size=output_size)
        return res_cpu.to(input.device)
    orig_fn = _orig_torch_ops.get("repeat_interleave", torch.repeat_interleave)
    return orig_fn(input, repeats, dim=dim, output_size=output_size)


def _patched_cumsum(input: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    orig_fn = _orig_torch_ops.get("cumsum", torch.cumsum)
    if (
        isinstance(input, torch.Tensor)
        and input.device.type == "tpu"
        and input.dtype in (torch.int64, torch.int32, torch.int16, torch.bool)
    ):
        return orig_fn(input.cpu(), *args, **kwargs).to(input.device)
    return orig_fn(input, *args, **kwargs)


def _patched_tensor_cumsum(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    orig_fn = _orig_torch_ops.get("tensor_cumsum", torch.Tensor.cumsum)
    if self.device.type == "tpu" and self.dtype in (
        torch.int64,
        torch.int32,
        torch.int16,
        torch.bool,
    ):
        return orig_fn(self.cpu(), *args, **kwargs).to(self.device)
    return orig_fn(self, *args, **kwargs)


@contextlib.contextmanager
def _scoped_qwen3_vl_torch_ops():
    """Temporarily override PyTorch ops with TPU workarounds during vision execution."""
    global _qwen3_vl_torch_ops_depth, _orig_torch_ops
    with _torch_ops_lock:
        if _qwen3_vl_torch_ops_depth == 0:
            _orig_torch_ops["masked_scatter"] = torch.masked_scatter
            _orig_torch_ops["tensor_masked_scatter"] = torch.Tensor.masked_scatter
            _orig_torch_ops["tensor_masked_scatter_"] = torch.Tensor.masked_scatter_
            _orig_torch_ops["repeat_interleave"] = torch.repeat_interleave
            _orig_torch_ops["cumsum"] = torch.cumsum
            _orig_torch_ops["tensor_cumsum"] = torch.Tensor.cumsum
            has_tb = hasattr(torch, "_C") and hasattr(torch._C, "_TensorBase")
            _orig_torch_ops["has_tb"] = has_tb
            if has_tb:
                _orig_torch_ops["tb_masked_scatter"] = getattr(
                    torch._C._TensorBase, "masked_scatter", None
                )
                _orig_torch_ops["tb_masked_scatter_"] = getattr(
                    torch._C._TensorBase, "masked_scatter_", None
                )

            torch.masked_scatter = _patched_masked_scatter
            torch.Tensor.masked_scatter = _patched_masked_scatter
            torch.Tensor.masked_scatter_ = _patched_masked_scatter_
            torch.repeat_interleave = _patched_repeat_interleave
            torch.cumsum = _patched_cumsum
            torch.Tensor.cumsum = _patched_tensor_cumsum
            if has_tb:
                try:
                    if _orig_torch_ops["tb_masked_scatter"] is not None:
                        torch._C._TensorBase.masked_scatter = _patched_masked_scatter
                    if _orig_torch_ops["tb_masked_scatter_"] is not None:
                        torch._C._TensorBase.masked_scatter_ = _patched_masked_scatter_
                except (TypeError, AttributeError):
                    pass

        _qwen3_vl_torch_ops_depth += 1
    try:
        yield
    finally:
        with _torch_ops_lock:
            _qwen3_vl_torch_ops_depth -= 1
            if _qwen3_vl_torch_ops_depth == 0:
                torch.masked_scatter = _orig_torch_ops["masked_scatter"]
                torch.Tensor.masked_scatter = _orig_torch_ops["tensor_masked_scatter"]
                torch.Tensor.masked_scatter_ = _orig_torch_ops["tensor_masked_scatter_"]
                torch.repeat_interleave = _orig_torch_ops["repeat_interleave"]
                torch.cumsum = _orig_torch_ops["cumsum"]
                torch.Tensor.cumsum = _orig_torch_ops["tensor_cumsum"]
                if _orig_torch_ops.get("has_tb"):
                    try:
                        if _orig_torch_ops["tb_masked_scatter"] is not None:
                            torch._C._TensorBase.masked_scatter = _orig_torch_ops[
                                "tb_masked_scatter"
                            ]
                        if _orig_torch_ops["tb_masked_scatter_"] is not None:
                            torch._C._TensorBase.masked_scatter_ = _orig_torch_ops[
                                "tb_masked_scatter_"
                            ]
                    except (TypeError, AttributeError):
                        pass
                _orig_torch_ops.clear()


def _patch_qwen3_vl_get_rope_index(modeling) -> None:
    """Patch Qwen3VLModel.get_rope_index with signature binding and
    CPU RoPE evaluation."""
    target_cls = getattr(modeling, "Qwen3VLModel", None)
    if target_cls is None:
        return

    _orig_get_rope_index = getattr(target_cls, "get_rope_index", None)
    if _orig_get_rope_index is None:
        return
    if getattr(_orig_get_rope_index, "_tpu_qwen3_vl_rope_index_patch", False):
        return

    def fix_grid(g):
        if g is not None and isinstance(g, torch.Tensor):
            if g.numel() == 0:
                return None
            if g.dim() == 1:
                return g.unsqueeze(0)
        return g

    def to_cpu(t, target_device_box):
        if isinstance(t, torch.Tensor):
            if target_device_box[0] is None and t.device.type != "cpu":
                target_device_box[0] = t.device
            return t.cpu()
        if isinstance(t, (tuple, list)):
            return type(t)(to_cpu(x, target_device_box) for x in t)
        if isinstance(t, dict):
            return {k: to_cpu(v, target_device_box) for k, v in t.items()}
        return t

    def to_device(r, target_device):
        if target_device is None:
            return r
        if isinstance(r, torch.Tensor):
            return r.to(target_device)
        if isinstance(r, (tuple, list)):
            return type(r)(to_device(x, target_device) for x in r)
        if isinstance(r, dict):
            return {k: to_device(v, target_device) for k, v in r.items()}
        return r

    sig = inspect.signature(_orig_get_rope_index)

    @functools.wraps(_orig_get_rope_index)
    def patched_get_rope_index(self, *args, **kwargs):
        try:
            bound = sig.bind(self, *args, **kwargs)
        except TypeError:
            bound = sig.bind_partial(self, *args, **kwargs)
        bound.apply_defaults()

        for param_name in ("image_grid_thw", "video_grid_thw"):
            if (
                param_name in bound.arguments
                and bound.arguments[param_name] is not None
            ):
                bound.arguments[param_name] = fix_grid(bound.arguments[param_name])

        target_device_box = [None]
        for k, v in list(bound.arguments.items()):
            if k == "self":
                continue
            bound.arguments[k] = to_cpu(v, target_device_box)

        call_args = bound.args[1:]
        call_kwargs = {k: v for k, v in bound.kwargs.items() if k != "self"}

        with _scoped_qwen3_vl_torch_ops():
            res = _orig_get_rope_index(self, *call_args, **call_kwargs)

        if target_device_box[0] is not None:
            res = to_device(res, target_device_box[0])
        return res

    patched_get_rope_index._tpu_qwen3_vl_rope_index_patch = True
    target_cls.get_rope_index = patched_get_rope_index
    logger.info("Applied TPU patch: Qwen3VLModel.get_rope_index.")


def _patch_qwen3_vl_vision_attention(modeling) -> None:
    """Patch Qwen3VLVisionAttention.forward to ensure cu_seqlens is on CPU."""
    target_cls = getattr(modeling, "Qwen3VLVisionAttention", None)
    if target_cls is None:
        return

    _orig_vision_attn_forward = getattr(target_cls, "forward", None)
    if _orig_vision_attn_forward is None:
        return
    if getattr(_orig_vision_attn_forward, "_tpu_qwen3_vl_vision_attn_patch", False):
        return

    sig = inspect.signature(_orig_vision_attn_forward)

    @functools.wraps(_orig_vision_attn_forward)
    def patched_vision_attn_forward(self, *args, **kwargs):
        try:
            bound = sig.bind(self, *args, **kwargs)
        except TypeError:
            bound = sig.bind_partial(self, *args, **kwargs)
        bound.apply_defaults()

        if "cu_seqlens" in bound.arguments:
            cu_seqlens = bound.arguments["cu_seqlens"]
            if isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.device.type != "cpu":
                bound.arguments["cu_seqlens"] = cu_seqlens.cpu()

        call_args = bound.args[1:]
        call_kwargs = {k: v for k, v in bound.kwargs.items() if k != "self"}

        with _scoped_qwen3_vl_torch_ops():
            return _orig_vision_attn_forward(self, *call_args, **call_kwargs)

    patched_vision_attn_forward._tpu_qwen3_vl_vision_attn_patch = True
    target_cls.forward = patched_vision_attn_forward
    logger.info("Applied TPU patch: Qwen3VLVisionAttention.forward.")


_VISION_MODEL_CANDIDATE_NAMES = (
    "Qwen3VLVisionModel",  # Standard Hugging Face transformers
    "Qwen3VisionTransformerPretrainedModel",  # HF PretrainedModel alternate convention
    "Qwen3_VisionTransformerPretrainedModel",  # Alternate HF naming convention
    "Qwen3_VisionTransformer",  # vLLM internal model naming
    "Qwen3VisionTransformer",  # Custom / alias modeling
)


def _patch_qwen3_vl_vision_transformer(modeling) -> None:
    """Patch vision encoder forward to scope PyTorch ops during vision encoding."""
    target_classes = []
    for name in _VISION_MODEL_CANDIDATE_NAMES:
        cls = getattr(modeling, name, None)
        if cls is not None and cls not in target_classes:
            target_classes.append(cls)

    def _make_patched_vision_forward(orig_forward):
        @functools.wraps(orig_forward)
        def patched_vision_forward(self, *args, **kwargs):
            with _scoped_qwen3_vl_torch_ops():
                return orig_forward(self, *args, **kwargs)

        patched_vision_forward._tpu_qwen3_vl_vision_transformer_patch = True
        return patched_vision_forward

    for target_cls in target_classes:
        _orig_vision_forward = getattr(target_cls, "forward", None)
        if _orig_vision_forward is None:
            continue
        if getattr(
            _orig_vision_forward, "_tpu_qwen3_vl_vision_transformer_patch", False
        ):
            continue

        target_cls.forward = _make_patched_vision_forward(_orig_vision_forward)
        logger.info("Applied TPU patch: %s.forward.", target_cls.__name__)


def maybe_patch_qwen3_vl(model_config: Optional["ModelConfig"] = None) -> bool | None:
    """Apply model-specific and PyTorch XLA op-level patches for Qwen3-VL on TPU.

    This function applies the following scoped patches:
    1. Qwen3VLModel.get_rope_index:
       - Grid Metadata Fix (`fix_grid`): Unsqueezes 1D `image_grid_thw`/`video_grid_thw`
         tensors (shape [3] -> [1, 3]) using signature binding.
       - CPU RoPE Evaluation: Evaluates 3D RoPE (Time, Height, Width) position ID
         calculation on host CPU and returns results back to TPU, preventing XLA
         lowering and device sync errors during 3D RoPE index construction.
    2. Qwen3VLVisionAttention.forward:
       - Moves `cu_seqlens` (cumulative visual patch sequence lengths) to CPU to avoid
         device mismatch in vision attention kernels without fabricating
         fallback sequences.
    3. Vision-encoder scoped PyTorch op overrides:
       - torch.masked_scatter / masked_scatter_: Replaces native TPU masked_scatter
         with strict 1D sequential indexing decomposition, validating source tensor size
         and eliminating unlowered XLA scan HLO nodes.
       - torch.repeat_interleave & torch.cumsum: Evaluates integer/bool TPU tensors
         on CPU scoped strictly to vision-encoder execution instead of
         process-wide mutation.
    """
    if not _is_qwen3_vl_model(model_config):
        return False

    modeling = None
    try:
        import transformers.models.qwen3_vl.modeling_qwen3_vl as modeling
    except ImportError as e:
        for mod_name, mod in sys.modules.items():
            if "qwen3_vl" in mod_name and hasattr(mod, "Qwen3VLModel"):
                modeling = mod
                break
        if modeling is None:
            logger.warning(
                "Qwen3-VL model detected but transformers.models.qwen3_vl "
                "could not be imported or located: %s",
                e,
            )
            return None

    _patch_qwen3_vl_get_rope_index(modeling)
    _patch_qwen3_vl_vision_attention(modeling)
    _patch_qwen3_vl_vision_transformer(modeling)
    return None


def _qwen3_vl_configs() -> tuple[type, ...]:
    """Configs of the models built on the Qwen3-VL vision tower and processor."""
    from transformers import Cosmos3OmniConfig, Qwen3VLConfig, Qwen3VLMoeConfig

    return (Qwen3VLConfig, Qwen3VLMoeConfig, Cosmos3OmniConfig)


def _has_qwen3_vl_vision(model_config: Optional["ModelConfig"]) -> bool:
    """Whether the model is Qwen3-VL, Qwen3-VL-MoE or Cosmos3."""
    return model_config is not None and isinstance(
        model_config.hf_config, _qwen3_vl_configs()
    )


def _collapse_video_placeholders(prompt: list[int], hf_config) -> list[int]:
    """Collapse each full video placeholder to the bare ``<|video_pad|>`` token."""
    video = hf_config.video_token_id
    full = [hf_config.vision_start_token_id, video, hf_config.vision_end_token_id]
    collapsed = []
    i = 0
    while i < len(prompt):
        if prompt[i : i + 3] == full:
            collapsed.append(video)
            i += 3
        else:
            collapsed.append(prompt[i])
            i += 1
    return collapsed


def maybe_patch_qwen3_vl_video_prompt(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Expand Qwen3-VL videos in the prompt format the models were trained on.

    The chat template writes a video as ``<|vision_start|><|video_pad|><|vision_end|>``.
    The processor Qwen3-VL and Cosmos3 were trained with (transformers < 5.10)
    replaces that whole triple with ``<t seconds><|vision_start|>...<|vision_end|>``
    per frame group (temporal patch). vLLM 0.33.0 follows transformers >= 5.10,
    which replaces only the bare video token and so leaves an outer
    ``<|vision_start|>``/``<|vision_end|>`` pair around every video, two tokens
    the model never saw. Collapsing the triple to the bare token before that
    replacement gives the trained layout for both prompt forms. Models with other
    configs that share the processor class, such as Qwen3.5, keep the stock one.

    TODO(https://github.com/vllm-project/vllm/issues/69473): delete this whole
    patch once vLLM expands these videos in the trained format, which the strict
    xfail ``test_upstream_expands_trained_video_layout`` reports by passing.
    """
    if not _has_qwen3_vl_vision(model_config):
        return False
    trained_configs = _qwen3_vl_configs()
    from vllm.model_executor.models import qwen3_vl

    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
    postprocess_prompt = processor_cls._postprocess_prompt

    def _postprocess_prompt(self, prompt: list[int]) -> list[int]:
        prompt = postprocess_prompt(self, prompt)
        hf_config = self.info.get_hf_config()
        if not isinstance(hf_config, trained_configs):
            return prompt
        return _collapse_video_placeholders(prompt, hf_config)

    processor_cls._postprocess_prompt = _postprocess_prompt
    logger.info(
        "Applied TPU patch: Qwen3-VL videos expand in the trained prompt format."
    )
    return None


def maybe_patch_qwen3_vl_image_hf_text(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Process Qwen3-VL images without the dummy prompt vLLM tokenizes and drops.

    vLLM's Qwen3-VL processor hands the HF processor a dummy prompt with one
    placeholder per item, which HF expands to one token per merged patch and
    tokenizes. vLLM discards those ids (the renderer has tokenized the real
    prompt), and the image fields come from the image processor alone. Skipping
    the prompt takes the HF step of Cosmos3-Super's 3-image request (5841 image
    tokens) from 30 to 19 ms. A request with a video keeps it, as Qwen3-VL's
    processor reads `input_ids` back from that call; so does an HF processor
    with a call of its own, as in the video patch below.
    """
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from transformers.processing_utils import ProcessorMixin
    from vllm.model_executor.models import qwen3_vl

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
    return None


# Set while this thread runs Qwen3-VL's `_apply_hf_processor_main`.
_qwen3_vl_hf_main = threading.local()


def maybe_patch_qwen3_vl_video_hf_text(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Process each Qwen3-VL video without the HF text vLLM discards.

    vLLM's Qwen3-VL processor calls the HF processor once per video with the
    text ``<|vision_start|><|video_pad|><|vision_end|>``, which HF expands and
    tokenizes; vLLM pops the ids and builds the video's tokens itself
    (`get_video_repl`), and the video processor computes the video fields
    without the text. Dropping the text takes the HF step of Cosmos3-Super's
    9360-patch video from 10.8 to 7.5 ms. The call is told apart by its
    `videos`, which upstream pops from the data of its other call. Only an HF
    processor whose call is `ProcessorMixin.__call__` drops the text, as that
    call reads the text for the tokenizer alone.
    """
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from transformers.processing_utils import ProcessorMixin
    from vllm.model_executor.models import qwen3_vl
    from vllm.multimodal.processing import context

    processor_cls = qwen3_vl.Qwen3VLMultiModalProcessor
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
    """`pos_embed_interpolate_native`'s corner indices and weights for an h x w
    grid, on the host, in spatial-merge order: `[4, h * w]` each."""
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


def _prepare_encoder_budget_inputs(
    self,
    mm_kwargs: dict | None,
    template: dict[str, torch.Tensor],
    upload: Callable[[torch.Tensor], torch.Tensor],
) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
    """The vision tower's inputs for one budget graph, at its template's shapes.

    Upstream builds the position embeddings and rotary tables with eager device
    ops shaped by each item's grid, so every new image layout compiles them,
    and the fused graph can differ from one request to the next. Here the
    layout-only parts (corner indices, bilinear weights, rotary position ids)
    are built on the host and padded to the budget's rows; the device only
    gathers and sums at the budget's shape. Padding rows come out zero, like
    the template's. Pixels pass through for the manager to pad: on the
    device, or as host item slices (`_select_encoder_items`), which it uploads
    in chunks of the budget (`rows_to_device`). Host tables reach the device by
    `upload`, which keeps them alive until the device has read them.
    `mm_kwargs=None` builds a stand-in that fills the budget, with host pixels
    (warm-up).
    """
    # Not at module top: this module loads at platform activation, before
    # vLLM's layers can import (docs/developers_guide/tpu_patch_mechanism.md).
    from vllm.model_executor.layers.attention.mm_encoder_attention import (
        MMEncoderAttention,
    )

    visual = self.visual
    merge = visual.spatial_merge_size
    template_embeds = template["pos_embeds"]
    rows = template_embeds.shape[0]
    if mm_kwargs is None:
        side = int(rows**0.5) // merge * merge
        grid = [(1, side, side)]
        # In the dtype vLLM's processor gives served pixels.
        stand_in = template["pixel_values"]
        pixels = [torch.zeros(stand_in.shape, dtype=self.model_config.dtype)]
    else:
        grid = [
            tuple(int(v) for v in g) for g in self._get_grid_thw_by_modality(mm_kwargs)
        ]
        pixels = self._get_pixel_values_by_modality(mm_kwargs)

    pad_to = template["cu_seqlens"].shape[0] - 1
    meta_cache = getattr(visual, "_tpu_budget_meta_cache", None)
    if meta_cache is None:
        meta_cache = {}
        visual._tpu_budget_meta_cache = meta_cache
    cache_key = (tuple(grid), rows, pad_to, template_embeds.dtype, visual.dtype)
    cached_meta = meta_cache.get(cache_key)
    if cached_meta is not None:
        values: dict[str, torch.Tensor | list[torch.Tensor] | None] = dict(cached_meta)
        values["pixel_values"] = pixels
        return values

    cos, sin = visual.rotary_pos_emb.get_cos_sin(
        visual.rotary_pos_emb.cos_sin_cache.shape[0]
    )
    corners = torch.zeros(4, rows, dtype=torch.long)
    weights = torch.zeros(4, rows, dtype=visual.dtype)
    # Padding rows read the zero row appended to the rotary tables below.
    pos_ids = torch.full((rows, 2), cos.shape[0], dtype=torch.long)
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

    with torch.no_grad():
        embeds = visual.pos_embed.weight[upload(corners)]
        embeds *= upload(weights).unsqueeze(-1)
        pos_ids = upload(pos_ids)
        pos_embeds = embeds.sum(dim=0).to(template_embeds.dtype).detach()
        rot_cos = (
            torch.nn.functional.pad(cos, (0, 0, 0, 1))[pos_ids].flatten(1).detach()
        )
        rot_sin = (
            torch.nn.functional.pad(sin, (0, 0, 0, 1))[pos_ids].flatten(1).detach()
        )

    # The attention metadata, as `Qwen3_VisionTransformer.prepare_encoder_metadata`
    # builds it for the replay buffers, but padded to the template's sequence
    # count for images too, so images and videos run one program per budget.
    grid_np = np.array(grid, dtype=np.int32)
    cu_seqlens = np.repeat(grid_np[:, 1] * grid_np[:, 2], grid_np[:, 0]).cumsum(
        dtype=np.int32
    )
    cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])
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
    seq_lens_dev = (
        None if sequence_lengths is None else upload(sequence_lengths).detach()
    )
    max_seqlen_t = torch.tensor(
        MMEncoderAttention.compute_max_seqlen(backend, cu_seqlens), dtype=torch.int32
    )
    cu_seqlens_dev = upload(
        MMEncoderAttention.maybe_recompute_cu_seqlens(
            backend,
            cu_seqlens,
            visual.hidden_size,
            visual.tp_size,
            host,
            fp8_padded_hidden_size=visual.fp8_padded_hidden_size,
        )
    ).detach()
    meta_entry: dict[str, torch.Tensor | list[torch.Tensor] | None] = {
        "pos_embeds": pos_embeds,
        "rotary_pos_emb_cos": rot_cos,
        "rotary_pos_emb_sin": rot_sin,
        "sequence_lengths": seq_lens_dev,
        "max_seqlen": max_seqlen_t,
        "cu_seqlens": cu_seqlens_dev,
    }
    # Materialize cached TPU tensors asynchronously once so repeated hits reuse
    # concrete device buffers with zero per-chunk eager gather/H2D overhead.
    from vllm_torchtpu.utils import synchronize_tensors

    tpu_tensors = [
        t
        for t in meta_entry.values()
        if isinstance(t, torch.Tensor) and t.device.type != "cpu"
    ]
    if tpu_tensors:
        synchronize_tensors(tpu_tensors, wait=False)
    if len(meta_cache) >= 16:
        meta_cache.pop(next(iter(meta_cache)))
    meta_cache[cache_key] = meta_entry
    values = dict(meta_entry)
    values["pixel_values"] = pixels
    return values


def _select_encoder_items(upstream):
    """Qwen3-VL's item selection, leaving host pixels as per-item slices.

    Upstream concatenates the selected items' pixels; on host batches that is
    a one-thread copy, so the slices go through the budget-inputs hook to the
    manager, which uploads them in chunks of the budget without one.
    """

    @functools.wraps(upstream)
    def select(self, mm_kwargs, indices):
        pixel_values = self._get_pixel_values_by_modality(mm_kwargs)
        if not isinstance(pixel_values, list) and (
            not indices or not pixel_values.is_cpu
        ):
            return upstream(self, mm_kwargs, indices)
        grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
        if not isinstance(pixel_values, list):
            offsets = np.cumsum([0] + [t * h * w for t, h, w in grid_thw])
            pixel_values = [
                pixel_values[offsets[i] : offsets[i + 1]] for i in range(len(grid_thw))
            ]
        # A list is already per-item slices: a group of a split host batch
        # (`MMEncoderManager._execute_local`), selected again by upstream.
        modality = self.get_input_modality(mm_kwargs)
        key = "pixel_values" if modality == "image" else "pixel_values_videos"
        return {
            key: [pixel_values[i] for i in indices],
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


def maybe_patch_qwen3_vl_budget_inputs(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Give the Qwen3-VL vision tower the encoder manager's budget-inputs and
    merge warm-up hooks, and host-batch item selection."""
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from vllm.model_executor.models import qwen3_vl

    from vllm_torchtpu.runner.mm_encoder_manager import (
        BUDGET_INPUTS_HOOK,
        MERGE_WARMUP_HOOK,
    )

    model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
    if (
        getattr(model_cls, BUDGET_INPUTS_HOOK, None)
        is not _prepare_encoder_budget_inputs
    ):
        setattr(model_cls, BUDGET_INPUTS_HOOK, _prepare_encoder_budget_inputs)
        setattr(model_cls, MERGE_WARMUP_HOOK, _finish_warmup_merge)
        model_cls.select_encoder_cudagraph_items = _select_encoder_items(
            model_cls.select_encoder_cudagraph_items
        )
        logger.info(
            "Applied TPU patch: Qwen3-VL builds encoder inputs at budget shapes."
        )
    return None


_ORIG_QWEN2_MLP_FORWARD: Callable | None = None


def _fused_swiglu_down_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused SiluAndMul + INT8 down_proj for Qwen2MLP; upstream forward otherwise."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.activation import SiluAndMul

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        fused_swiglu_down_proj,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    dn = getattr(self, "down_proj", None)
    if (
        envs.TPU_V6E_FUSED_SWIGLU_DOWN
        and dn is not None
        and isinstance(getattr(self, "act_fn", None), SiluAndMul)
        and isinstance(getattr(dn, "quant_method", None), VllmFp8LinearMethodTPU)
        and dn.weight.dtype == torch.int8
        and tuple(dn.weight.shape) in ((6400, 5120), (12800, 5120))
        and getattr(dn, "bias", None) is None
        and not getattr(dn, KEEP_VLLM_LAYOUT_ATTR, False)
        and getattr(dn, "input_is_parallel", True)
    ):
        gate_up, _ = self.gate_up_proj(x)
        w8a16_max_rows = getattr(dn.quant_method, "w8a16_max_rows", 0)
        out = fused_swiglu_down_proj(
            gate_up, dn.weight, dn.weight_scale, w8a16_max_rows=w8a16_max_rows
        )
        if getattr(dn, "reduce_results", False) and getattr(dn, "tp_size", 1) > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out
    assert _ORIG_QWEN2_MLP_FORWARD is not None
    return _ORIG_QWEN2_MLP_FORWARD(self, x)


def maybe_patch_qwen3_vl_fused_swiglu_down(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Install the fused SwiGLU + INT8 down_proj forward on Qwen2MLP."""
    global _ORIG_QWEN2_MLP_FORWARD
    from vllm_torchtpu import envs

    if not envs.TPU_V6E_FUSED_SWIGLU_DOWN:
        return None
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from vllm.model_executor.models import qwen2

    if _ORIG_QWEN2_MLP_FORWARD is None:
        _ORIG_QWEN2_MLP_FORWARD = qwen2.Qwen2MLP.forward
        qwen2.Qwen2MLP.forward = _fused_swiglu_down_mlp_forward
        logger.info("Applied TPU patch: Qwen3-VL fused SwiGLU + INT8 down_proj.")
    return None


def maybe_patch_qwen3_vl_local_vit(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Build the Qwen3-VL vision tower replicated (no TP, no collectives).

    Keeps --mm-encoder-tp-mode=weights so EncoderCudaGraphManager retains
    use_dp=False and layout_free=True, while every TP rank runs the ViT
    locally on a full replica of its weights.
    """
    from vllm_torchtpu import envs

    if not envs.TPU_LOCAL_VIT_NO_COLLECTIVES:
        return None
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False

    def _always_true(*_args, **_kwargs) -> bool:
        return True

    patched = []
    for mod_name in (
        "vllm.model_executor.models.vision",
        "vllm.model_executor.models.qwen3_vl",
        "vllm.model_executor.models.qwen2_5_vl",
        "vllm.model_executor.models.qwen2_vl",
    ):
        try:
            mod = __import__(mod_name, fromlist=["is_vit_use_data_parallel"])
        except Exception:
            continue
        if hasattr(mod, "is_vit_use_data_parallel"):
            # pyrefly: ignore[missing-attribute]
            mod.is_vit_use_data_parallel = _always_true
            patched.append(mod_name.rsplit(".", 1)[-1])
    logger.info(
        "Applied TPU patch: replicated local Qwen3-VL ViT (patched=%s).",
        patched,
    )
    return None


_UPSTREAM_QWEN3_VL_FORWARD: Callable | None = None


def _embed_input_ids_sp_local(
    self,
    input_ids: torch.Tensor,
    window: torch.Tensor,
    own_local_idx: torch.Tensor,
    own_mask: torch.Tensor,
    full_is_mm: torch.Tensor,
    exchange: Any,
    compact_src_idx: torch.Tensor | None = None,
    own_text_idx: torch.Tensor | None = None,
    use_pallas_merge: bool = False,
) -> torch.Tensor:
    """TP-rank-local text + vision + deepstack embedding merge (TP=2 SP).

    Compact path (``compact_src_idx``/``own_text_idx`` given, i.e. at most
    ``k_text`` non-multimodal tokens, as in a video prefill): embeds only those
    text token IDs, gathered on device so async-scheduled token substitutions
    stay identical on both ranks, which shrinks the ``VocabParallelEmbedding``
    collective to ``k_text`` rows. When the shapes allow, one Pallas kernel
    then emits ``(own_embeds, ds0, ds1, ds2)`` from the vision window directly.

    Otherwise: embeds the full ``input_ids``, takes this rank's rows with the
    device-tensor ``exchange.own_rows`` and merges with
    ``window[own_local_idx]`` + ``torch.where``.
    """
    if compact_src_idx is not None and own_text_idx is not None:
        from vllm_torchtpu.utils import synchronize_tensors

        compact_ids = input_ids[compact_src_idx]
        compact_text = self._embed_text_input_ids(
            compact_ids,
            self.language_model.embed_input_ids,
            is_multimodal=None,
        )
        # Flush the VocabParallelEmbedding all_reduce identically on both TP
        # ranks before the rank-local merge, so with
        # TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false it is not
        # fused into rank-divergent graphs.
        synchronize_tensors([compact_text], wait=False)

        if use_pallas_merge and getattr(self, "use_deepstack", False):
            num_levels = int(self.deepstack_num_level)
            vdim = int(self.visual_dim)
            if (
                num_levels == 3
                and window.dtype == torch.bfloat16
                and compact_text.dtype == torch.bfloat16
                and int(window.shape[0]) >= 136
                and (int(window.shape[0]) % 8) == 0
                and int(window.shape[1]) == vdim * 4
                and (vdim % 128) == 0
                and (int(own_local_idx.shape[0]) % 128) == 0
                and (int(compact_text.shape[0]) % 128) == 0
            ):
                from vllm_torchtpu.kernels.flash_attention import (
                    v6e_vision_backbone_kernels as vbb,
                )

                own_embeds, ds0, ds1, ds2 = vbb.sp_local_mm_text_merge_v6e(
                    window, compact_text, own_local_idx, own_text_idx, own_mask
                )
                self._sp_local_deepstack = (ds0, ds1, ds2)
                return own_embeds
        text_own = compact_text[own_text_idx]
    else:
        text_full = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=full_is_mm,
        )
        text_own = exchange.own_rows(text_full)
    vis_own = window[own_local_idx]
    m = own_mask.unsqueeze(-1)
    if getattr(self, "use_deepstack", False):
        num_levels = int(self.deepstack_num_level)
        vdim = int(self.visual_dim)
        chunks = torch.split(vis_own, [vdim] * (1 + num_levels), dim=-1)
        own_embeds = torch.where(m, chunks[0], text_own)
        zeros = torch.zeros_like(chunks[1])
        self._sp_local_deepstack = tuple(torch.where(m, c, zeros) for c in chunks[1:])
    else:
        own_embeds = torch.where(m, vis_own, text_own)
        self._sp_local_deepstack = None
    return own_embeds


def _sp_local_qwen3_vl_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors=None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs: object,
):
    from vllm.distributed import get_pp_group
    from vllm.sequence import IntermediateTensors

    backbone = self.language_model.model
    sp = getattr(backbone, "sp_prefill_int8", None)
    full_tokens = int(positions.shape[-1])
    if (
        sp is None
        or not sp.serves(full_tokens)
        or sp.exchange.world != 2
        or intermediate_tensors is not None
        or inputs_embeds is None
        or not get_pp_group().is_first_rank
    ):
        self._sp_local_deepstack = None
        assert _UPSTREAM_QWEN3_VL_FORWARD is not None
        return _UPSTREAM_QWEN3_VL_FORWARD(
            self,
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    half_tokens = full_tokens // 2
    staged_local_ds = getattr(self, "_sp_local_deepstack", None)
    if staged_local_ds is not None and int(inputs_embeds.shape[0]) == half_tokens:
        self._sp_local_deepstack = None
        ds_tensors = IntermediateTensors(
            {f"deepstack_input_embeds_{i}": t for i, t in enumerate(staged_local_ds)}
        )
        return backbone(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=None,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=ds_tensors,
        )

    # Every other SP-served step (warmup, text-only, no staged deepstack):
    # shard inputs_embeds and deepstack to [half_tokens, H] with the
    # device-tensor `sp.exchange.own_rows`. Never slice by a Python-int rank,
    # so lazy collectives such as the VocabParallelEmbedding all_reduce
    # compile to identical HLO on both ranks.
    self._sp_local_deepstack = None
    sharded_embeds = (
        inputs_embeds
        if int(inputs_embeds.shape[0]) == half_tokens
        else sp.exchange.own_rows(inputs_embeds)
    )
    ds_buf = getattr(self, "deepstack_input_embeds", None)
    has_active_ds = (
        getattr(self, "deepstack_input_embeds_num_tokens", 0) != 0
        or getattr(self, "_transient_deepstack", None) is not None
    )
    if ds_buf and not has_active_ds:
        # No active deepstack (profile run, warmup, text-only prefill): build
        # the [half_tokens, H] zero inputs directly instead of materializing
        # num_levels x [full_tokens, H] just to slice half of it.
        n_lv = int(getattr(self, "deepstack_num_level", len(ds_buf)))
        t0 = ds_buf[0]
        if half_tokens <= int(t0.size(0)):
            sharded_ds = IntermediateTensors(
                {
                    f"deepstack_input_embeds_{i}": ds_buf[i][:half_tokens]
                    for i in range(n_lv)
                }
            )
        else:
            sharded_ds = IntermediateTensors(
                {
                    f"deepstack_input_embeds_{i}": torch.zeros(
                        (half_tokens, int(t0.size(1))),
                        dtype=t0.dtype,
                        device=t0.device,
                    )
                    for i in range(n_lv)
                }
            )
        return backbone(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=None,
            inputs_embeds=sharded_embeds,
            deepstack_input_embeds=sharded_ds,
        )

    full_ds = self._get_deepstack_input_embeds(full_tokens)
    try:
        sharded_ds = None
        if full_ds is not None:
            sharded_ds = IntermediateTensors(
                {
                    k: (
                        v if int(v.shape[0]) == half_tokens else sp.exchange.own_rows(v)
                    )
                    for k, v in full_ds.tensors.items()
                }
            )
        del full_ds
        return backbone(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=None,
            inputs_embeds=sharded_embeds,
            deepstack_input_embeds=sharded_ds,
        )
    finally:
        self._clear_deepstack_input_embeds(full_tokens)


def maybe_patch_qwen3_vl_sp_local_halo(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Install the SP-local video embedding merge and deepstack forward."""
    from vllm_torchtpu import envs

    if not envs.TPU_VIT_SP_LOCAL_HALO:
        return None
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from vllm.model_executor.models import qwen3_vl

    global _UPSTREAM_QWEN3_VL_FORWARD
    model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
    if _UPSTREAM_QWEN3_VL_FORWARD is None:
        _UPSTREAM_QWEN3_VL_FORWARD = model_cls.forward
        model_cls.forward = _sp_local_qwen3_vl_forward
        model_cls.embed_input_ids_sp_local = _embed_input_ids_sp_local
        logger.info(
            "Applied TPU patch: SP-local video embedding halo merge + deepstack."
        )
    return None


def maybe_patch_qwen3_vl_zero_deepstack_cache(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Cache zero deepstack IntermediateTensors slices on steady decode (T <= 256).

    ``Qwen3VLForConditionalGeneration._get_deepstack_input_embeds`` executes
    eagerly on every forward pass and creates 3 TPU buffer slices even when
    ``deepstack_input_embeds_num_tokens == 0``. Reusing cached slices avoids
    per-step eager TPU slice dispatches during text decode.
    """
    import functools

    from vllm_torchtpu import envs

    if not envs.TPU_ZERO_DEEPSTACK_DECODE_CACHE:
        return None
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from vllm.model_executor.models import qwen3_vl

    target_cls = getattr(qwen3_vl, "Qwen3VLForConditionalGeneration", None)
    if target_cls is None:
        return False
    orig_get = getattr(target_cls, "_get_deepstack_input_embeds", None)
    if orig_get is None:
        return False
    if getattr(orig_get, "_tpu_zero_deepstack_cache_patch", False):
        return None

    @functools.wraps(orig_get)
    def _cached_get_deepstack_input_embeds(self, num_tokens: int):
        deepstack = getattr(self, "deepstack_input_embeds", None)
        if (
            deepstack
            and num_tokens <= 256
            and getattr(self, "deepstack_input_embeds_num_tokens", 0) == 0
            and num_tokens <= deepstack[0].size(0)
        ):
            buf_ids = tuple(id(t) for t in deepstack)
            if getattr(self, "_tpu_zero_deepstack_buf_ids", None) != buf_ids:
                self._tpu_zero_deepstack_buf_ids = buf_ids
                self._tpu_zero_deepstack_cache = {}
            cached = self._tpu_zero_deepstack_cache.get(num_tokens)
            if cached is not None:
                return cached
            res = orig_get(self, num_tokens)
            if res is not None:
                self._tpu_zero_deepstack_cache[num_tokens] = res
            return res
        return orig_get(self, num_tokens)

    _cached_get_deepstack_cache_attr = "_tpu_zero_deepstack_cache_patch"
    setattr(_cached_get_deepstack_input_embeds, _cached_get_deepstack_cache_attr, True)
    target_cls._get_deepstack_input_embeds = _cached_get_deepstack_input_embeds
    logger.info(
        "Applied TPU patch: cached zero _get_deepstack_input_embeds for decode "
        "(T<=256, TPU_ZERO_DEEPSTACK_DECODE_CACHE=1)."
    )
    return None


def maybe_patch_qwen3_vl_transient_deepstack(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Shrink the persistent Qwen3-VL deepstack buffer to [256, H] per level.

    Upstream ``Qwen3VLForConditionalGeneration.__init__`` allocates
    ``num_levels x [max_num_batched_tokens, hidden_size]`` on device for
    CUDA-graph fixed-address staging. XLA does not need fixed addresses, so
    keep a small zero buffer for decode buckets (T <= 256, compatible with
    TPU_ZERO_DEEPSTACK_DECODE_CACHE) and hold prefill deepstack embeddings
    transiently between ``embed_input_ids`` and ``forward``. This frees the
    HBM for KV cache and drops the copy_/zero_ into the staging buffer.
    """
    import functools

    from vllm_torchtpu import envs

    if not envs.TPU_TRANSIENT_DEEPSTACK:
        return None
    if model_config is None or not _has_qwen3_vl_vision(model_config):
        return False
    from vllm.model_executor.models import qwen3_vl
    from vllm.sequence import IntermediateTensors

    target_cls = getattr(qwen3_vl, "Qwen3VLForConditionalGeneration", None)
    if target_cls is None:
        return False
    if getattr(target_cls, "_tpu_transient_deepstack_patch", False):
        return None

    _max_persistent_rows = 256
    orig_init = target_cls.__init__

    @functools.wraps(orig_init)
    def _shrunk_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._transient_deepstack = None
        ds_buf = getattr(self, "deepstack_input_embeds", None)
        if ds_buf and int(ds_buf[0].size(0)) > _max_persistent_rows:
            t0 = ds_buf[0]
            old_rows = int(t0.size(0))
            hidden = int(t0.size(1))
            n_lv = len(ds_buf)
            reclaimed_mib = (
                n_lv * (old_rows - _max_persistent_rows) * hidden * t0.element_size()
            ) / (1024.0 * 1024.0)
            self.deepstack_input_embeds = [
                torch.zeros(
                    (_max_persistent_rows, hidden),
                    dtype=t0.dtype,
                    device=t0.device,
                )
                for _ in range(n_lv)
            ]
            del ds_buf
            logger.info(
                "TPU_TRANSIENT_DEEPSTACK: shrunk persistent deepstack buffer "
                "[%d -> %d, %d] x %d (~%.1f MiB HBM reclaimed).",
                old_rows,
                _max_persistent_rows,
                hidden,
                n_lv,
                reclaimed_mib,
            )

    def _transient_set_deepstack(self, deepstack_input_embeds: torch.Tensor) -> None:
        if not getattr(self, "deepstack_input_embeds", None):
            return
        num_tokens = int(deepstack_input_embeds.size(1))
        self._transient_deepstack = [
            deepstack_input_embeds[idx].contiguous()
            for idx in range(self.deepstack_num_level)
        ]
        self.deepstack_input_embeds_num_tokens = num_tokens

    def _transient_get_deepstack(self, num_tokens: int) -> IntermediateTensors | None:
        ds_buf = getattr(self, "deepstack_input_embeds", None)
        if not ds_buf:
            return None
        transient = getattr(self, "_transient_deepstack", None)
        if transient is not None:
            out: dict[str, torch.Tensor] = {}
            for idx in range(self.deepstack_num_level):
                t = transient[idx]
                cur = int(t.size(0))
                if cur == num_tokens:
                    out[f"deepstack_input_embeds_{idx}"] = t
                elif cur > num_tokens:
                    out[f"deepstack_input_embeds_{idx}"] = t[:num_tokens]
                else:
                    out[f"deepstack_input_embeds_{idx}"] = torch.nn.functional.pad(
                        t, (0, 0, 0, num_tokens - cur)
                    )
            return IntermediateTensors(out)
        t0 = ds_buf[0]
        if num_tokens <= int(t0.size(0)):
            return IntermediateTensors(
                {
                    f"deepstack_input_embeds_{idx}": ds_buf[idx][:num_tokens]
                    for idx in range(self.deepstack_num_level)
                }
            )
        return IntermediateTensors(
            {
                f"deepstack_input_embeds_{idx}": torch.zeros(
                    (num_tokens, int(t0.size(1))),
                    dtype=t0.dtype,
                    device=t0.device,
                )
                for idx in range(self.deepstack_num_level)
            }
        )

    def _transient_clear_deepstack(self, num_tokens: int) -> None:
        del num_tokens
        self._transient_deepstack = None
        self.deepstack_input_embeds_num_tokens = 0

    target_cls.__init__ = _shrunk_init
    target_cls._set_deepstack_input_embeds = _transient_set_deepstack
    target_cls._get_deepstack_input_embeds = _transient_get_deepstack
    target_cls._clear_deepstack_input_embeds = _transient_clear_deepstack
    target_cls._tpu_transient_deepstack_patch = True
    logger.info(
        "Applied TPU patch: transient Qwen3-VL deepstack staging "
        "(persistent zero buffer capped at 256 rows, TPU_TRANSIENT_DEEPSTACK=1)."
    )
    return None
