# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Muse Spark text, vision and audio model for TPU.

Upstream source: ``MuseSparkOmniMixin`` in ``vllm/models/muse_spark/common/omni.py``
and ``vllm/models/muse_spark/nvidia/multimodal.py``; the processor, the towers
and the checkpoint renames are reused. The towers sit under ``self.model`` next
to the TPU text stack, so construction, encoding and weight mapping differ from
upstream. Images also run as bucketed encoder replay (``vision_replay.py``).
"""

import itertools
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
import vllm.envs as vllm_envs
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.model_executor.models.vision import (
    get_load_balance_assignment,
    is_vit_use_data_parallel,
)
from vllm.models.muse_spark.common.omni import OMNI_WEIGHTS_MAPPER, MuseSparkOmniMixin
from vllm.models.muse_spark.common.processor import (
    AUDIO_TARGET_SAMPLE_RATE,
    MuseSparkOmniDummyInputsBuilder,
    MuseSparkOmniMultiModalProcessor,
    MuseSparkOmniProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.transformers_utils.processor import get_processor_config

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.multimodal_utils import merge_multimodal_embeddings
from vllm_torchtpu.layers.adapter.quantization.unquantized import VllmUnquantizedConfig
from vllm_torchtpu.utils import (
    dp_engines_in_lockstep,
    fresh_buffer,
    synchronize_tensors,
)

from .audio import AutoEncoder, reachable_audio_shapes
from .layers import MuseRMSNorm
from .model import MuseSparkForCausalLM, _MuseModelComponents
from .vision import NaViT
from .vision_replay import MuseVisionReplayMixin

if TYPE_CHECKING:
    from transformers import BatchFeature


class _VisionProjection(RowParallelLinear):
    """The vision-to-text projection, typed so ``_mark_tower_model`` finds it."""


class MuseSparkHostAudioProcessor(MuseSparkOmniMultiModalProcessor):
    """Upstream's omni processor with raw waveforms kept on the host."""

    def _get_mm_fields_config(
        self,
        hf_inputs: "BatchFeature",
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        config = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        if "input_features" in config:
            # The audio tower pads them on the host (audio.py).
            config["input_features"] = MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            )
        return config


@MULTIMODAL_REGISTRY.register_processor(
    MuseSparkHostAudioProcessor,
    info=MuseSparkOmniProcessingInfo,
    dummy_inputs=MuseSparkOmniDummyInputsBuilder,
)
# Upstream's mixin and SupportsMultiModal annotate get_language_model's return
# type differently.
# pyrefly: ignore[inconsistent-inheritance]
class MuseSparkForConditionalGeneration(
    MuseSparkOmniMixin,
    MuseSparkForCausalLM,
    MuseVisionReplayMixin,
    SupportsMultiModal,
):
    """Muse Spark: text stack plus NaViT vision and waveform audio."""

    # Narrows the mixin's nn.Module to this model's component holder.
    # pyrefly: ignore[bad-override-mutable-attribute]
    model: _MuseModelComponents
    # Every tower tensor must load: vLLM checks for never-loaded parameters only
    # in unquantized checkpoints.
    ignored_weight_prefixes = ()
    # Upstream's vision and audio renames, with the towers kept under model.
    hf_to_vllm_mapper = MuseSparkForCausalLM.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_regex={
            pattern: name
            for pattern, name in OMNI_WEIGHTS_MAPPER.orig_to_new_regex.items()
            if "audio" in pattern.pattern or "vision" in pattern.pattern
        },
        orig_to_new_stacked={f".attn.{p}_proj.": (".attn.qkv_proj.", p) for p in "qkv"},
        orig_to_new_prefix={
            "vision_model.": "model.vision_tower.",
            "vision_projection.": "model.vision_projection.",
            "audio_encoder.": "model.audio_tower.",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # The mixin's __init__ builds upstream's tower layout; build ours instead.
        MuseSparkForCausalLM.__init__(self, vllm_config=vllm_config, prefix=prefix)
        parallel = vllm_config.parallel_config
        mm_config = vllm_config.model_config.get_multimodal_config()
        if dp_engines_in_lockstep(parallel):
            if any(mm_config.get_limit_per_prompt(m) for m in ("video", "audio")):
                raise ValueError(
                    "Muse Spark DP attention with EP supports image inputs only; "
                    'set --limit-mm-per-prompt \'{"video": 0, "audio": 0}\''
                )
            if (
                mm_config.get_limit_per_prompt("image")
                and not vllm_config.compilation_config.cudagraph_mm_encoder
            ):
                raise ValueError(
                    "Muse Spark image inputs with DP attention and EP require "
                    "cudagraph_mm_encoder=True; set image to 0 for text-only serving"
                )

        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        vision_config = hf_config.vision_config
        audio_config = hf_config.audio_config
        adapter_output_dim = hf_config.projector_hidden_size
        llm_hidden_size = hf_config.text_config.hidden_size
        processor = get_processor_config(
            model_config.model, revision=model_config.revision
        )
        try:
            self._max_image_tokens = int(
                processor["image_processor"]["max_image_tokens"]
            )
        except KeyError as error:
            raise ValueError(
                "Muse Spark needs image_processor.max_image_tokens in the "
                f"processor config of {model_config.model}"
            ) from error
        dense = VllmUnquantizedConfig()
        audio_limit = mm_config.get_limit_per_prompt("audio")
        self._max_model_len = model_config.max_model_len
        self._audio_sample_rate = processor.get("feature_extractor", {}).get(
            "sampling_rate", AUDIO_TARGET_SAMPLE_RATE
        )
        scheduler_config = vllm_config.scheduler_config
        self._max_audio_items = scheduler_config.max_num_seqs * audio_limit
        # The runner's encoder budget replaces it in precompile_audio_encoder.
        self._audio_batch_tokens = scheduler_config.max_num_encoder_input_tokens

        with set_current_vllm_config(vllm_config, prefix=prefix):
            # The mixin's type-checking stub of this context manager has no
            # return type; SupportsMultiModal's implementation runs.
            # pyrefly: ignore[bad-context-manager]
            # The towers are not direct children, so they are found by type.
            with self._mark_tower_model(
                vllm_config, {"image", "video"}, targets=(NaViT, _VisionProjection)
            ):
                with set_model_tag("NaViTEncoder", is_encoder=True):
                    self.model.vision_tower = NaViT(
                        vision_config,
                        projector_hidden_size=adapter_output_dim,
                        max_num_image_tokens=self._max_image_tokens,
                        quant_config=dense,
                        prefix=maybe_prefix(prefix, "model.vision_tower"),
                    )
                self.model.vision_projection = _VisionProjection(
                    input_size=adapter_output_dim,
                    output_size=llm_hidden_size,
                    bias=False,
                    input_is_parallel=False,
                    quant_config=dense,
                    prefix=maybe_prefix(prefix, "model.vision_projection"),
                )
                self.perception_emb_norm = MuseRMSNorm(
                    llm_hidden_size, eps=1e-5, has_weight=False
                )

            # pyrefly: ignore[bad-context-manager]
            with self._mark_tower_model(vllm_config, "audio", targets=AutoEncoder):
                with set_model_tag("AutoEncoder", is_encoder=True):
                    self.model.audio_tower = AutoEncoder(
                        latent_channels=audio_config.out_hidden_size,
                        patch_size=math.prod(audio_config.patch_sizes),
                        kernel_size=audio_config.conv_kernel_size,
                        patchify_sizes=tuple(audio_config.patch_sizes),
                        d_models=tuple(audio_config.hidden_sizes),
                        n_layers=tuple(audio_config.depths),
                        mlp_ratio=audio_config.mlp_ratio,
                        norm_eps=audio_config.rms_norm_eps,
                        prefix=maybe_prefix(prefix, "model.audio_tower"),
                        # Upstream replicates the encoder on every TP rank.
                        disable_tp=False,
                    )
                if audio_limit and vllm_config.compilation_config.compile_mm_encoder:
                    # Waveforms arrive padded to static buckets (audio.py).
                    self.model.audio_tower._encode_prefill = torch.compile(
                        self.model.audio_tower._encode_prefill,
                        backend="tpu",
                        fullgraph=True,
                        dynamic=False,
                    )

        self._patch_height = vision_config.patch_size
        self._patch_width = vision_config.patch_size
        self._patch_temporal = vision_config.patch_temporal
        self._downsample_factor = vision_config.merge_size

        self._vision_num_heads = vision_config.num_attention_heads
        self._use_vision_dp = is_vit_use_data_parallel(self._vision_num_heads)
        # Encoder replay serves images only.
        self._replays_images = mm_config.get_limit_per_prompt("image") > 0
        self._vision_forward_patches = envs.MM_ENCODER_FRAME_CHUNK_PATCH_SIZE

    def _process_image_input(
        self,
        images: torch.Tensor | list[torch.Tensor],
        target_hw: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """One [C, H, W] tensor per image item.

        Eager encoding and encoder replay both take this list, so an image item
        with several frames is rejected on both paths instead of reaching NaViT
        as a video clip.
        """
        items = MuseSparkOmniMixin._process_image_input(self, images, target_hw)
        for item in items:
            if item.dim() != 3:
                raise ValueError(f"Expected [C, H, W] image items, got {item.shape}")
        return items

    def _image_items(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        return self._process_image_input(
            mm_kwargs["images"], mm_kwargs.get("image_target_hw")
        )

    def _project_vision(self, h_vision: torch.Tensor) -> torch.Tensor:
        """Project NaViT tokens to the text width and apply perception_emb_norm."""
        h_vision, _ = self.model.vision_projection(h_vision)
        return self.perception_emb_norm(h_vision)

    def _encode_vision(self, vision_items: list[torch.Tensor]) -> list[torch.Tensor]:
        """NaViT -> vision_projection -> perception_emb_norm, split per item."""
        if not vision_items:
            return []
        if self._use_vision_dp:
            h_vision = self._run_dp_sharded_navit(vision_items)
        else:
            h_vision = self._run_vision_tower(vision_items)
        h_vision = self._project_vision(h_vision)

        patch_counts = [self._get_patch_count(item) for item in vision_items]
        assert h_vision.shape[0] == sum(patch_counts), (
            f"NaViT output {h_vision.shape[0]} patches != calculated "
            f"{sum(patch_counts)}. Per-item: {patch_counts}, "
            f"shapes: {[x.shape for x in vision_items]}"
        )
        return list(h_vision.split(patch_counts))

    def _run_vision_tower(self, vision_items: list[torch.Tensor]) -> torch.Tensor:
        """NaViT over the items, in forwards of at most
        ``MM_ENCODER_FRAME_CHUNK_PATCH_SIZE`` patches when it is set.

        Videos split between temporal clips, which NaViT encodes as separate
        sequences, so the concatenated output is unchanged. An image or a clip
        above the budget runs in a forward of its own. The runner's video chunker
        only recognizes ``pixel_values_videos``. On TPU each forward is
        enqueued before the next is traced, as the runner's video chunker does,
        so its activations can be freed in between.
        """
        budget = self._vision_forward_patches
        tower = self.model.vision_tower
        if budget <= 0 or not vision_items:
            return tower(vision_items)
        factor = self._downsample_factor**2
        frames = self._patch_temporal
        pieces = []
        for item in vision_items:
            if item.dim() == 4:
                clip_patches = self._get_patch_count(item[:frames]) * factor
                step = max(1, budget // clip_patches) * frames
                pieces += [item[i : i + step] for i in range(0, item.shape[0], step)]
            else:
                pieces.append(item)
        groups, group, patches = [], [], 0
        for piece in pieces:
            size = self._get_patch_count(piece) * factor
            if group and patches + size > budget:
                groups.append(group)
                group, patches = [], 0
            group.append(piece)
            patches += size
        groups.append(group)
        outputs = []
        for group in groups:
            out = tower(group)
            if out.device.type == "tpu":
                synchronize_tensors(out, wait=False)
            outputs.append(out)
        return torch.cat(outputs)

    def _encode_audio(
        self,
        input_features: torch.Tensor | list[torch.Tensor],
        sample_counts: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Encode raw waveforms through the AutoEncoder in one bucketed call."""
        if isinstance(input_features, torch.Tensor):
            if input_features.dim() >= 2:
                input_features = [
                    input_features[i] for i in range(input_features.shape[0])
                ]
            elif sample_counts is not None and sample_counts.numel() > 1:
                counts = sample_counts.tolist()
                if sum(counts) != input_features.shape[0]:
                    raise ValueError(
                        f"Flat audio samples {input_features.shape[0]} do not "
                        f"match audio_sample_counts {counts}"
                    )
                input_features = list(input_features.split(counts))
            else:
                input_features = [input_features]
        # Audio uses tok_embeddings_norm; perception norm applies only to vision.
        norm = self.model.language_model.tok_embeddings_norm
        return self.model.audio_tower(
            input_features, post=norm, max_batch_tokens=self._audio_batch_tokens
        )

    def precompile_audio_encoder(self, max_step_tokens: int) -> None:
        """Run every audio bucket and batch shape decoded requests can reach.

        A waveform fits the encoder budget, the context and
        ``VLLM_MAX_AUDIO_DECODE_DURATION_S``; one call holds up to
        ``max_num_seqs`` times the per-prompt audio limit.
        """
        tower = self.model.audio_tower
        if not isinstance(tower, AutoEncoder):
            return
        self._audio_batch_tokens = max_step_tokens
        max_samples = (
            vllm_envs.VLLM_MAX_AUDIO_DECODE_DURATION_S * self._audio_sample_rate
        )
        max_tokens = min(
            max_step_tokens, self._max_model_len, -(-max_samples // tower.patch_size)
        )
        for bucket, batch in reachable_audio_shapes(
            max_tokens, self._max_audio_items, max_step_tokens
        ):
            wav = torch.zeros(bucket * tower.patch_size * tower.data_channels)
            outputs = self._encode_audio([wav] * batch)
            if outputs and outputs[0].device.type == "tpu":
                # AutoEncoder submits with wait=False; finish compiling each shape
                # before returning so warmup timing and cache stats include it.
                synchronize_tensors(outputs)

    def _run_dp_sharded_navit(
        self,
        vision_items: list[torch.Tensor],
    ) -> torch.Tensor:
        """Shard images across TP ranks, then gather embeddings in input order."""
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()

        patch_counts = [self._get_patch_count(item) for item in vision_items]

        shuffle_indices, gpu_sample_counts, gpu_loads = get_load_balance_assignment(
            patch_counts, tp_size
        )
        cum_gpu_sample_counts = [0, *itertools.accumulate(gpu_sample_counts)]

        local_image_indices = shuffle_indices[
            cum_gpu_sample_counts[tp_rank] : cum_gpu_sample_counts[tp_rank + 1]
        ]
        local_vision_items = [vision_items[i] for i in local_image_indices]
        local_output = self._run_vision_tower(local_vision_items)

        # Patch counts already include downsampling.
        max_output_per_rank = max(gpu_loads) if max(gpu_loads) > 0 else 0

        current_len = local_output.shape[0]
        if current_len < max_output_per_rank:
            padding = torch.empty(
                max_output_per_rank - current_len,
                local_output.shape[1],
                dtype=local_output.dtype,
                device=local_output.device,
            )
            local_output_padded = torch.cat([local_output, padding], dim=0)
        else:
            local_output_padded = local_output

        # After rank-divergent encoding, an eager all-gather pairs across ranks
        # only with its input and output materialized.
        materialized = fresh_buffer(local_output_padded)
        synchronize_tensors(materialized)
        gathered = tensor_model_parallel_all_gather(materialized, dim=0)
        synchronize_tensors(gathered)

        original_order = [torch.Tensor()] * len(vision_items)
        for rank in range(tp_size):
            rank_start = rank * max_output_per_rank
            count = gpu_sample_counts[rank]
            if count == 0:
                continue
            rank_image_indices = shuffle_indices[
                cum_gpu_sample_counts[rank] : cum_gpu_sample_counts[rank + 1]
            ]
            embed_offset = rank_start
            for img_idx in rank_image_indices:
                img_patches = patch_counts[img_idx]
                original_order[img_idx] = gathered[
                    embed_offset : embed_offset + img_patches
                ]
                embed_offset += img_patches

        return torch.cat(original_order, dim=0)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Merge modality embeddings after tok_embeddings_norm, as upstream does,
        keeping the text path's FP32 residual dtype."""
        h = self.model.language_model.embed_input_ids(input_ids)
        return merge_multimodal_embeddings(h, multimodal_embeddings, is_multimodal)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="model.language_model",
            connector=["model.vision_projection.", "perception_emb_norm."],
            tower_model=["model.vision_tower.", "model.audio_tower."],
        )
