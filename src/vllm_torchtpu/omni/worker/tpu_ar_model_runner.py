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
"""TPU model runner for autoregressive vLLM-Omni stages."""

from typing import Any

import torch
from vllm.logger import init_logger
from vllm.multimodal.utils import (
    group_and_batch_mm_kwargs,
    set_mm_embedding_modality,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import PIN_MEMORY, set_torch_threads_for_runtime
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)

from vllm_torchtpu.omni.patches.qwen3omni_thinker import (
    _AUDIO_CHUNK_BUCKETS,
    maybe_patch_qwen3_omni_thinker,
)
from vllm_torchtpu.omni.worker.tpu_model_runner import OmniTPUModelRunner
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Model capability flags that ``GPUARModelRunner`` reads (through
# ``_model_omni_flag``) to drive the per-step preprocess / postprocess hooks.
# vLLM-Omni models set them in ``__init__``: the Qwen3-Omni thinker sets both
# to False, the talker sets both to True.
_UNSUPPORTED_HOOK_FLAGS = ("has_preprocess", "has_postprocess")

# Modalities with static TPU encoder buckets ready for startup precompilation.
# Vision ("image") is added once vision patch bucketing and DeepStack clearing
# land so startup warmup never runs an unbucketed dummy image or leaves stale
# DeepStack buffers populated.
_PRECOMPILE_MM_MODALITIES: frozenset[str] = frozenset({"audio"})


def _build_mm_dummy_batch(
    mm_budget: Any,
    modality: str,
    device: torch.device,
) -> dict[str, Any] | None:
    """Build one batched dummy multimodal input dict for ``modality``.

    Upstream: ``GPUModelRunner._get_mm_dummy_batch`` (removed from
    ``vllm-torchtpu`` when ``gpu_model_runner.py`` was vendored in #3631).
    """
    dummy_mm_inputs = mm_budget.get_dummy_encoder_profile_inputs(modality, 1)
    return next(
        (
            mm_kwargs_batch
            for _, _, mm_kwargs_batch in group_and_batch_mm_kwargs(
                dummy_mm_inputs,
                device=device,
                pin_memory=PIN_MEMORY,
            )
        ),
        None,
    )


def _expand_mm_dummy_batches(
    modality: str, dummy_batch: dict[str, Any]
) -> list[dict[str, Any]]:
    """Expand a dummy multimodal batch to warm every static encoder bucket."""
    if modality == "audio" and isinstance(
        dummy_batch.get("audio_feature_lengths"), torch.Tensor
    ):
        audio_key = next(
            (
                key
                for key in ("input_audio_features", "input_features")
                if isinstance(dummy_batch.get(key), torch.Tensor)
            ),
            None,
        )
        if audio_key is not None:
            feats = dummy_batch[audio_key]
            lens = dummy_batch["audio_feature_lengths"]
            mask = dummy_batch.get("feature_attention_mask")
            expanded: list[dict[str, Any]] = []
            for b in _AUDIO_CHUNK_BUCKETS:
                num_frames = b * 100
                batch: dict[str, Any] = {
                    **dummy_batch,
                    audio_key: feats.new_zeros((*feats.shape[:-1], num_frames)),
                    "audio_feature_lengths": torch.tensor(
                        [num_frames], dtype=lens.dtype, device=lens.device
                    ),
                }
                if mask is not None and isinstance(mask, torch.Tensor):
                    batch["feature_attention_mask"] = mask.new_ones(
                        (*mask.shape[:-1], num_frames)
                    )
                expanded.append(batch)
            return expanded
    return [dummy_batch]


class TPUARModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for autoregressive stages; counterpart of ``GPUARModelRunner``.

    Serves stages that vLLM's own execute-and-sample loop covers, which is
    what the Qwen3-Omni thinker-only pipeline needs. What ``GPUARModelRunner``
    adds on top of that loop is refused with ``NotImplementedError`` rather
    than approximated, each where it can first be seen:

    - at construction, a stage config that needs inter-stage connectors
      (``needs_omni_connector``): every stage of a multi-stage pipeline sends
      or receives payloads through them, and they are not wired on TPU;
    - at construction, speculative decoding (``speculative_config``): draft-model
      auxiliary hidden states are not verified or wired on ``TPUARModelRunner``;
    - at ``load_model``, a model that declares the per-step
      ``preprocess`` / ``postprocess`` hooks (``has_preprocess`` /
      ``has_postprocess``): the talker path, which runs multi-token
      prediction around every step.

    ``OmniConnectorModelRunnerMixin`` sits on this leaf, as upstream, so the
    connector methods have their home when the multi-stage work lands.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if needs_omni_connector(self.model_config):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}) needs inter-stage Omni "
                "connectors, which are not wired on TPU yet. Run the thinker-only "
                "pipeline (qwen3_omni_moe_thinking.yaml) or another single-stage "
                "deployment."
            )
        if self.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): speculative decoding "
                "(speculative_config) is not supported by TPUARModelRunner yet."
            )

    def load_model(self) -> None:
        """Load the stage model, then refuse one whose hooks nobody would call."""
        maybe_patch_qwen3_omni_thinker(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
        super().load_model()
        model = self.get_model()
        has_unsupported_flags = [
            flag
            for flag in _UNSUPPORTED_HOOK_FLAGS
            if bool(getattr(model, flag, False))
        ]
        if len(has_unsupported_flags) > 0:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(model).__name__} declares {', '.join(has_unsupported_flags)}, "
                "so it relies on the per-step preprocess/postprocess hooks (the "
                "talker's multi-token prediction), which TPUARModelRunner does not "
                "run yet."
            )

    def capture_model(self) -> None:
        super().capture_model()
        if self.enforce_eager or not self.supports_mm_inputs or not self._pp_is_first:
            return
        # Trace compiled multimodal encoders under the serving thread count so
        # TPUWorker.compile_or_warm_up_model()'s trailing call (pre-vllm-torchtpu
        # #2823) does not trigger a TorchDynamo GLOBAL_STATE num_threads re-trace.
        set_torch_threads_for_runtime()
        self._precompile_mm_inputs()

    @torch.no_grad()
    def _precompile_mm_inputs(self) -> None:
        """Warm static audio encoder buckets and multimodal merge graphs.

        Upstream: ``GPUModelRunner._dummy_mm_run`` (for
        ``mm_budget.get_dummy_encoder_profile_inputs``,
        ``group_and_batch_mm_kwargs``, ``model.embed_multimodal``, and
        ``mm_budget.reset_cache()``) and ``TPUModelRunner``'s
        ``num_tokens_paddings`` bucket sweep.
        Stayed the same: builds dummy multimodal inputs per active modality from
        ``self.mm_budget``, runs ``embed_multimodal``, and resets
        ``self.mm_budget``'s dummy cache afterward.
        Adapted for TPU: sorts ``modalities`` so TP ranks run collectives in
        lockstep, restricts warmup to ``_PRECOMPILE_MM_MODALITIES`` (static
        audio buckets), expands audio dummy batches across all
        ``_AUDIO_CHUNK_BUCKETS``, and warms ``self._get_model_inputs`` across
        ``self.num_tokens_paddings`` per warmed modality.
        """
        if self.mm_budget is None or not self.mm_budget.mm_max_toks_per_item:
            return
        # Sort modalities so every TP worker runs the same encoder (and its TP
        # collectives) in lockstep; MultiModalBudget builds its dict from a set
        # whose iteration order varies across processes with PYTHONHASHSEED.
        modalities = [
            modality
            for modality in sorted(self.mm_budget.mm_max_toks_per_item)
            if modality in _PRECOMPILE_MM_MODALITIES
        ]
        if not modalities:
            return
        with self._precompile_timed("multimodal encoders and merge"):
            warmed_embeds: list[tuple[str, torch.Tensor]] = []
            for modality in modalities:
                batched_dummy_mm_inputs = _build_mm_dummy_batch(
                    self.mm_budget, modality, self.device
                )
                if batched_dummy_mm_inputs is None:
                    continue
                sample_embed: torch.Tensor | None = None
                for bucket_inputs in _expand_mm_dummy_batches(
                    modality, batched_dummy_mm_inputs
                ):
                    dummy_encoder_outputs = self.model.embed_multimodal(**bucket_inputs)
                    if not dummy_encoder_outputs:
                        continue
                    outputs_list = list(dummy_encoder_outputs)
                    synchronize_tensors(outputs_list)
                    if sample_embed is None:
                        sample_embed = outputs_list[0]
                if sample_embed is None:
                    logger.warning_once(
                        "embed_multimodal returned no embeddings for modality "
                        "%r during TPU multimodal precompilation; skipping.",
                        modality,
                    )
                    continue
                warmed_embeds.append((modality, sample_embed))
            self.mm_budget.reset_cache()
            if not warmed_embeds:
                return
            token_buckets = [n for n in self.num_tokens_paddings if n > 0]
            for modality, sample_embed in warmed_embeds:
                dummy_mm = set_mm_embedding_modality(
                    torch.zeros_like(sample_embed[:1]), modality
                )
                for num_tokens in token_buckets:
                    dummy_input_ids = torch.zeros(
                        (num_tokens,), dtype=torch.int32, device=self.device
                    )
                    is_multimodal = torch.zeros((num_tokens,), dtype=torch.bool)
                    is_multimodal[0] = True
                    _, inputs_embeds = self._get_model_inputs(
                        dummy_input_ids, ([dummy_mm], is_multimodal)
                    )
                    if inputs_embeds is not None:
                        synchronize_tensors(inputs_embeds)

    def forward_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[torch.Tensor | IntermediateTensors, torch.Tensor | None]:
        """Run the stage model and return ``(hidden_states, aux_hidden_states)``.

        vLLM-Omni's runner (``OmniGPUModelRunner._model_forward``) normalises
        whatever an Omni stage model returns through ``model.make_omni_output``
        into an ``OmniOutput``: the text hidden states to sample from plus the
        multimodal sidecar the next stage consumes. ``TPUModelRunner.forward_model``
        instead unwraps by shape, for vLLM's ``(hidden_states,
        aux_hidden_states)`` draft-model convention, which an ``OmniOutput``
        (a four-field NamedTuple) or a staged thinker's ``(hidden_states,
        captured_layers)`` would match by accident. This override applies the
        Omni contract when ``make_omni_output`` is present (pipeline-parallel
        ``IntermediateTensors`` pass through, everything else goes through
        ``make_omni_output`` and only ``text_hidden_states`` continues; the
        sidecar is dropped because ``__init__`` refuses multi-stage configs),
        and falls back to ``TPUModelRunner.forward_model``'s unwrapping for
        plain vLLM models that do not define ``make_omni_output``.
        """
        kwargs: dict[str, Any] = {}
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        out = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if isinstance(out, IntermediateTensors):
            return out, None
        # @support_torch_compile may hand a single tensor back as a 1-element
        # list or tuple; the same unwrap as TPUModelRunner.forward_model.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        if isinstance(out, OmniOutput):
            return out.text_hidden_states, None
        make_omni_output = getattr(self.model, "make_omni_output", None)
        if callable(make_omni_output):
            omni_out = make_omni_output(out)
            return omni_out.text_hidden_states, None
        if isinstance(out, (list, tuple)) and len(out) == 2:
            return out[0], out[1]
        return out, None
