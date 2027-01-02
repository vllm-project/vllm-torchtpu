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
"""Hy4-Flash's DFly drafter: its checkpoint settings and speculator config.

DFly drafts `dfly_block_size - 1` tokens per request in one forward of
`dfly_block_size` queries, as DFlash does, so `HYV4FlashDFlyConfig`
subclasses vLLM's `DFlashSpeculatorConfig`. Its weights are the target
checkpoint's own `model.dfly_layers.*` tensors, and its settings the `dfly_*`
keys at the top level of the target's `config.json`.

Imports no torch: vLLM resolves the config by name in every process.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

METHOD = "dfly"
# The draft model class (`dfly.py`), registered in vLLM's model registry.
DRAFT_ARCHITECTURE = "HYV4FlashDFlyForCausalLM"
_SPARSE_ATTENTION = "deepseek_sparse_attention"
# Most drafts a step verifies. The drafter proposes up to
# `settings.MAX_DRAFTER_DRAFTS` of them itself: the checkpoint's block,
# extended past its trained length by the drafter's later mask slots. A
# longer window needs the token memory (`Settings.dfly_memory`), which fills
# its later drafts; the config hook checks that (`settings.drafter_drafts`).
# A verify window of 1 + 13 tokens is the longest the IndexPool keeps keys
# for (`models/hy_v4_flash/kernels/indexpool.py` `ring_rows`).
MAX_DRAFTS = 13


@dataclasses.dataclass(frozen=True)
class DFlySettings:
    """A Hy4-Flash checkpoint's `dfly_*` settings, checked against what the
    TPU port runs."""

    # Queries per request: the bonus token, then `block_size - 1` drafts.
    block_size: int
    # Target layer whose MLA cache draft layer `i` writes and reads.
    kv_layers: tuple[int, ...]
    # Target layer whose IndexPool selection draft layer `i` attends to.
    index_layers: tuple[int, ...]
    mask_token_id: int
    # The dense FFN width, or None to take it from the checkpoint's tensors.
    ffn_width: int | None
    hidden_correction_width: int
    # Whether the attention output goes through `post_proj_norm`.
    post_proj_norm: bool

    @property
    def num_layers(self) -> int:
        return len(self.kv_layers)

    @classmethod
    def from_config(cls, hf_config: Any) -> DFlySettings:
        """The settings of `hf_config` (the top-level Hy4-Flash config).

        Raises:
            ValueError: The checkpoint has no DFly drafter or invalid settings.
            NotImplementedError: A setting the TPU port does not run.
        """
        text = hf_config.get_text_config()

        def get(name: str, default: Any = None) -> Any:
            return getattr(hf_config, f"dfly_{name}", default)

        block_size = get("block_size")
        num_layers = get("num_hidden_layers")
        if not _positive(block_size) or block_size < 2 or not _positive(num_layers):
            raise ValueError(
                "The checkpoint has no DFly drafter: dfly_block_size >= 2 and "
                "dfly_num_hidden_layers >= 1 are required"
            )
        for name, want, default in (
            ("mtp_fusion", "slot0", "slot0"),
            ("enable_hidden_correction", True, True),
            ("enable_ihc", False, False),
            ("mlp_type", "dense", "dense"),
            ("attn_causal", True, True),
            ("context_local_window", None, None),
        ):
            if get(name, default) != want:
                raise NotImplementedError(
                    f"DFly on TPU runs only dfly_{name}={want!r}, got "
                    f"{get(name, default)!r}"
                )
        kv_layers = _target_layers(get("target_kv_layers"), num_layers, text)
        index_layers = _target_layers(get("target_index_layer"), num_layers, text)
        if len(set(kv_layers)) != num_layers:
            raise ValueError("DFly needs distinct dfly_target_kv_layers")
        # The draft attends to the target's own IndexPool selection.
        selected = text.compressed_indexer_group_topk * (
            text.compressed_indexer_compress_ratio
        )
        if get("target_index_topk", selected) != selected:
            raise NotImplementedError(
                f"DFly on TPU attends to the target's {selected} selected keys, "
                f"not dfly_target_index_topk={get('target_index_topk')}"
            )
        mask_token_id = get("mask_token_id")
        if type(mask_token_id) is not int or not 0 <= mask_token_id < text.vocab_size:
            raise ValueError("DFly's dfly_mask_token_id is outside the vocabulary")
        ffn_width = get("intermediate_size")
        correction = get("hidden_correction_intermediate_size", text.hidden_size)
        post_proj_norm = get("attn_post_proj_norm")
        if (ffn_width is not None and not _positive(ffn_width)) or not _positive(
            correction
        ):
            raise ValueError("DFly's FFN widths must be positive integers")
        if post_proj_norm not in (None, True, False):
            raise ValueError("dfly_attn_post_proj_norm must be a boolean")
        return cls(
            block_size=block_size,
            kv_layers=kv_layers,
            index_layers=index_layers,
            mask_token_id=mask_token_id,
            ffn_width=ffn_width,
            hidden_correction_width=correction,
            post_proj_norm=post_proj_norm is not False,
        )


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def _target_layers(value: Any, num_layers: int, text: Any) -> tuple[int, ...]:
    """One sparse-attention target layer per draft layer (an int stands for
    the same layer for every draft layer)."""
    layers = [value] * num_layers if type(value) is int else value
    if (
        not isinstance(layers, list)
        or len(layers) != num_layers
        or any(type(i) is not int or not 0 <= i < len(text.layer_types) for i in layers)
    ):
        raise ValueError(f"DFly needs one target layer per draft layer, got {value!r}")
    for i in layers:
        if text.layer_types[i] != _SPARSE_ATTENTION:
            raise ValueError(f"DFly target layer {i} is not a sparse-attention layer")
    return tuple(layers)


class HYV4FlashDFlyConfig(DFlashSpeculatorConfig):
    """`method="dfly"`: Hy4-Flash's DFly drafter, read from the target
    checkpoint and built as `DRAFT_ARCHITECTURE`."""

    # vLLM's GPU model runner builds this class; the TPU model runner builds
    # the registered proposer for the draft architecture instead.
    speculator_class = "vllm_torchtpu.models.hy_v4_flash.dfly_proposer.DFlyProposer"
    supports_watermarking = False

    @classmethod
    def matches(cls, spec: SpeculativeConfig) -> bool:
        return False

    @classmethod
    def default_model(cls, spec: SpeculativeConfig) -> str | None:
        return spec.target_model_config.model

    @classmethod
    def transformers_backend_hf_overrides(
        cls, spec: SpeculativeConfig
    ) -> dict[str, Any] | None:
        # Replaces vLLM's draft config rewrites: the draft config is the
        # target's, built as the DFly model.
        return {"architectures": [DRAFT_ARCHITECTURE]}

    @classmethod
    def adapt_draft_model_config(cls, spec: SpeculativeConfig) -> None:
        # Not DFlash's, which rewrites the config as an EAGLE draft's.
        if spec.model != spec.target_model_config.model:
            raise ValueError("DFly's weights are in the target checkpoint")
        target_tp = spec.target_parallel_config.tensor_parallel_size
        if spec.draft_tensor_parallel_size not in (None, target_tp):
            raise ValueError("DFly runs at the target's tensor parallel size")
        DFlySettings.from_config(spec.draft_model_config.hf_config)

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: SpeculativeConfig) -> None:
        settings = DFlySettings.from_config(spec.draft_model_config.hf_config)
        drafts = settings.block_size - 1
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = drafts
        elif not drafts <= spec.num_speculative_tokens <= MAX_DRAFTS:
            raise ValueError(
                f"DFly drafts dfly_block_size - 1 = {drafts} to {MAX_DRAFTS} "
                f"tokens, not num_speculative_tokens={spec.num_speculative_tokens}"
            )

    @property
    def uses_aux_hidden_states(self) -> bool:
        # The target's final hidden state only.
        return False

    def hash_factors(self) -> list[Any]:
        return [METHOD]


def register_dfly_method() -> None:
    """Make `--speculative-config '{"method": "dfly"}'` build
    `HYV4FlashDFlyConfig`. Applied at plugin load (`patch_registry`), in every
    process, before any speculative config is parsed."""
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    register_speculative_method(METHOD, f"{__name__}.HYV4FlashDFlyConfig")
