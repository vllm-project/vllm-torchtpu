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
from __future__ import annotations

import contextlib
import copy
import os
import time
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as F
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model_loader

from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackendImpl,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    _force_draft_tp1,
    disable_ep_weight_filter_for_replicated_draft,
    dp_lockstep_num_reqs,
    fit_rows,
    maybe_share_embeddings,
    maybe_share_lm_head,
    normalize_draft_config,
)
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def _draft_has_moe_layers(draft_model: torch.nn.Module) -> bool:
    """Whether a draft carries MoE layers, i.e. emits EP collectives.

    Missing a MoE draft here is a hang, not an error: under EP-DP lockstep
    the busy rank's draft forward waits on all-to-alls that the idle ranks never issue.
    """
    from vllm.model_executor.layers.fused_moe import MoERunner
    from vllm.model_executor.models.interfaces import is_mixture_of_experts

    if is_mixture_of_experts(draft_model):
        return True
    return any(isinstance(m, MoERunner) for m in draft_model.modules())


def _apply_draft_rope_override(hf_config) -> None:
    """Optionally force the draft head's RoPE layout before construction.

    Upstream Qwen3DFlash resolves ``is_neox_style`` from the draft config
    (default neox). A layout mismatch with how the head was distilled is
    silent: acceptance collapses to ~1 with no error. ``TPU_DFLASH_DRAFT_ROPE_NEOX``
    = ``1`` forces neox, ``0`` forces interleaved (GPT-J); unset keeps the
    checkpoint-resolved value.
    """
    raw = os.environ.get("TPU_DFLASH_DRAFT_ROPE_NEOX", "").strip().lower()
    if not raw:
        logger.info(
            "DFlash/DSpark: draft RoPE is_neox_style=%s (checkpoint-resolved).",
            getattr(hf_config, "is_neox_style", True),
        )
        return
    neox = raw not in ("0", "false", "no")
    setattr(hf_config, "is_neox_style", neox)
    logger.warning(
        "DFlash/DSpark: TPU_DFLASH_DRAFT_ROPE_NEOX forces draft RoPE "
        "is_neox_style=%s.",
        neox,
    )


class DFlashProposer:
    """DFlash draft proposer for TPU.

    Implements a parallel block-level speculative decoding framework.
    """

    def __init__(
        self,
        runner: TPUModelRunner,
        vllm_config: VllmConfig,
    ):
        self.runner = runner
        self.vllm_config = vllm_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.speculative_config = speculative_config

        # Read and normalize draft configurations
        hf_config = self.speculative_config.draft_model_config.hf_config
        self.dflash_config = normalize_draft_config(hf_config)
        self.mask_token_id = self.dflash_config["mask_token_id"]
        self._target_layer_ids = list(self.dflash_config.get("target_layer_ids", []))
        # TODO: Derive default target layers from the target model's
        # `get_eagle3_default_aux_hidden_state_layers()` in `load_model` and/or
        # support `use_aux_hidden_state=False` to match upstream DFlash.
        if not self._target_layer_ids:
            raise ValueError(
                "DFlash/DSpark requires target layer ids in the draft config "
                "(one of eagle_aux_hidden_state_layer_ids, dspark_target_layer_ids, "
                "target_layer_ids, or dflash_config.target_layer_ids)."
            )

        draft_tp = self.speculative_config.draft_tensor_parallel_size
        target_tp = self.vllm_config.parallel_config.tensor_parallel_size
        # Default to (draft_tp == target tp) when unset. vLLM's
        # _verify_and_get_draft_tp already resolves an unset value to target tp
        # for dflash, but set it explicitly here so self-documented.
        if draft_tp is None:
            draft_tp = target_tp
            self.speculative_config.draft_tensor_parallel_size = draft_tp
        # Only two draft parallelisms are supported: fully REPLICATED (tp=1) or
        # SHARDED across the whole TP group (draft_tp == target_tp).
        if draft_tp not in (1, target_tp):
            raise ValueError(
                f"dflash draft_tensor_parallel_size={draft_tp} is unsupported "
                f"on TPU: it must be 1 (replicated draft) or {target_tp} "
                f"(== target tensor_parallel_size, sharded draft)."
            )
        self._draft_replicated = draft_tp == 1
        # Independent from replication: target TP1 / draft TP1 can alias.
        self._draft_tp_matches_target = draft_tp == target_tp
        logger.info(
            "DFlash draft parallelism: %s (draft_tp=%s).",
            "REPLICATED (tp=1)" if self._draft_replicated else "SHARDED",
            draft_tp,
        )

        self._max_model_len = vllm_config.model_config.max_model_len
        self.draft_model = None
        self._draft_has_moe_cache: bool | None = None
        self._draft_attn_layer_names: set[str] | None = None
        self.draft_chunks: list[DraftChunkInputs] | None = None
        self._static_attn_tensors_cache: dict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        # Keyed by (num_tokens, num_reqs, num_blocks); one entry per replay
        # shape, see `_dummy_kv_update_inputs`.
        self._dummy_kv_input_cache: dict[
            tuple, tuple[list[torch.Tensor], AttentionMetadata]
        ] = {}
        # Keyed by the chunk's padded request count; the all-zero
        # `draft_lengths` a chunk without spec metadata routes on.
        self._zero_draft_lengths_cache: dict[int, torch.Tensor] = {}
        # Opt-in per-block per-output-channel FP8 `fc` aux-hidden projection
        # (`TPU_DFLASH_FC_FP8=1`, default OFF): halves replicated `fc.weight`
        # HBM (671 -> 335.5 MiB/core, +20K KV tokens) and eliminates `torch.cat`
        # (5x DUS) by accumulating per-aux-layer FP8 matmuls in FP32.
        self._use_fp8_fc = False
        self._fp8_fc_w_blocks: list[torch.Tensor] | None = None
        self._fp8_fc_w_scales: list[torch.Tensor] | None = None
        self._fp8_fc_op_mod = None
        # Canonical (k, n) transpose of self.draft_model.model._fused_kv_weight
        # built once at load time to avoid per-step transposed F.linear.
        self._fused_kv_weight_t: torch.Tensor | None = None
        # Whether the target model returns SP-sharded `[T/TP, H]` aux hidden
        # states on SP buckets (`ERGO_SP_AUX_SHARDED=1`). Populated in load_model().
        self._target_sp_aux_sharded = False
        self._target_sp_min_tokens = 0

    @property
    def block_size(self) -> int:
        """Tokens per request in a draft forward (see _query_block_size)."""
        return self._query_block_size(self.speculative_config.num_speculative_tokens)

    def _draft_uses_batched_decode_rpa(self) -> bool:
        """True when every draft attention layer uses batched RPA (`RPAd`) with
        `decode_query_size >= self.block_size` (and no DCP).

        Routing `q_len == block_size` draft blocks to `RPAd` (`[N, N, N]`) instead
        of `RPAm` (`[0, 0, N]`) avoids the `RPAm` prefill/mixed fallback
        (`b=2, q=1024`), cutting 5-layer SW-32768 DSpark draft attention 12-17x
        (`9.09 -> 0.73 ms` at B=8, `18.44 -> 1.09 ms` at B=16).
        """
        if self.draft_model is None:
            return False
        found_attn = False
        for layer in self.draft_model.model.layers:
            sub_attn = getattr(layer, "self_attn", None)
            attn_obj = (
                getattr(sub_attn, "attn", None) if sub_attn is not None else None
            )
            if attn_obj is None:
                continue
            found_attn = True
            attn_impl = attn_obj.impl
            if not isinstance(attn_impl, PallasBatchedRPAAttentionBackendImpl):
                return False
            if getattr(attn_impl, "decode_query_size", 1) < self.block_size:
                return False
            if getattr(attn_impl, "dcp_world_size", 1) > 1:
                return False
        return found_attn

    def _draft_request_distribution(self, num_reqs: int) -> list[int]:
        if self._draft_uses_batched_decode_rpa():
            return [num_reqs, num_reqs, num_reqs]
        return [0, 0, num_reqs]

    def _get_static_attn_tensors(
        self, padded_num_reqs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch or create persistent static TPU tensors for draft
        attention metadata.
        """
        if padded_num_reqs not in self._static_attn_tensors_cache:
            qsl = (
                torch.arange(
                    padded_num_reqs + 1, dtype=torch.int32, device=self.runner.device
                )
                * self.block_size
            )
            rd = torch.tensor(
                self._draft_request_distribution(padded_num_reqs),
                dtype=torch.int32,
                device=self.runner.device,
            )
            self._static_attn_tensors_cache[padded_num_reqs] = (qsl, rd)
        return self._static_attn_tensors_cache[padded_num_reqs]

    bucketed_drafts = True

    # Whether load_model overwrites the draft's embed_tokens/lm_head with the
    # target's unconditionally. DSpark sets this False to honor the draft's
    # has_own_embed_tokens / has_own_lm_head flags instead.
    _force_share_target_embeddings = True

    @staticmethod
    def _chunk_num_reqs_device(chunk: DraftChunkInputs) -> torch.Tensor:
        """The chunk's live request count as a device scalar (int32, 0-d).

        Read from the attention metadata's `request_distribution`, whose last
        entry is the chunk's request count, so no extra upload is needed. As a
        tensor it stays out of the compiled builders' program keys; a Python
        int would compile one program per request count.
        """
        return chunk.attn_ctx.request_distribution[2]

    def _query_block_size(self, K: int) -> int:
        """Query tokens per request: 1 anchor + K mask slots. DSpark's dense
        layout overrides this to K (the anchor is the first prediction)."""
        return K + 1

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk: DraftChunkInputs
    ) -> None:
        """Receives the second output of a chunk's
        `_dflash_forward_and_sample`; `chunk_index` 0 starts a `propose`."""

    def load_model(self, target_model) -> None:
        """Load the draft model, share embeddings, and tag target layers."""
        # Tag the target model to extract aux hidden states. The default +1
        # matches upstream (`target_layer_ids` name the layer whose OUTPUT is
        # captured, i.e. the residual entering layer id+1). Diagnostic override:
        # `TPU_DFLASH_AUX_LAYER_OFFSET` (int, default 1).
        aux_offset = int(os.environ.get("TPU_DFLASH_AUX_LAYER_OFFSET", "1"))
        target_layers = [idx + aux_offset for idx in self._target_layer_ids]
        logger.info(
            "DFlash/DSpark: target_layer_ids=%s -> aux capture layers %s "
            "(offset %d).",
            list(self._target_layer_ids),
            target_layers,
            aux_offset,
        )
        if hasattr(target_model, "set_aux_hidden_state_layers"):
            target_model.set_aux_hidden_state_layers(tuple(target_layers))
        elif hasattr(target_model, "model") and hasattr(
            target_model.model, "_set_aux_hidden_state_layers"
        ):
            target_model.model._set_aux_hidden_state_layers(tuple(target_layers))
        else:
            raise RuntimeError(
                "Target model does not support _set_aux_hidden_state_layers"
            )
        logger.info(
            "Tagged target model for DFlash auxiliary hidden states extraction."
        )

        # Snapshot the target's attention layer names before the draft model
        # adds its own; diff after load gives us the draft layer names.
        target_attn_layer_names = set(
            get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase).keys()
        )

        self._load_draft_model()

        inner_target = getattr(target_model, "model", None)
        target_sp_aux = bool(getattr(inner_target, "_sp_aux_sharded", False))
        if target_sp_aux and (
            callable(
                getattr(self.draft_model, "tpu_precompute_and_store_context_kv", None)
            )
            or getattr(type(self.draft_model), "owns_context_kv", False)
        ):
            logger.warning(
                "DFlash/DSpark: draft model owns context KV projection; "
                "disabling target ERGO_SP_AUX_SHARDED."
            )
            inner_target._sp_aux_sharded = False
            target_sp_aux = False
        self._target_sp_aux_sharded = target_sp_aux
        self._target_sp_min_tokens = int(getattr(inner_target, "_sp_min_tokens", 0))

        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config, AttentionLayerBase
        )
        self._draft_attn_layer_names = (
            set(all_attn_layers.keys()) - target_attn_layer_names
        )
        for name in self._draft_attn_layer_names:
            all_attn_layers[name].is_draft_layer = True
        self._apply_draft_kv_scales(
            [
                all_attn_layers[n]
                for n in sorted(
                    self._draft_attn_layer_names,
                    key=lambda s: [int(t) if t.isdigit() else t for t in s.split(".")],
                )
            ]
        )

        # Share Embeddings and LM Head. DFlash drafts always predict target
        # vocab, so sharing is forced; DSpark overrides the flag because a
        # reduced-vocab checkpoint carries its own lm_head/embed_tokens.
        assert self.draft_model is not None
        maybe_share_embeddings(
            self.draft_model,
            target_model,
            self._draft_tp_matches_target,
            force_share=self._force_share_target_embeddings,
        )
        # Target embeddings may be wider than the draft's compute dtype
        # (e.g. Ergo stores tok_embeddings in FP32 while running in BF16).
        # Cast the shared embed_input_ids output so vLLM < PR #71117 does not
        # feed FP32 activations into BF16 draft layers.
        draft_dtype = getattr(self.vllm_config.model_config, "dtype", None)
        embed_tokens = getattr(self.draft_model.model, "embed_tokens", None)
        embed_weight = getattr(embed_tokens, "weight", None)
        if (
            draft_dtype is not None
            and embed_weight is not None
            and embed_weight.dtype != draft_dtype
            and hasattr(self.draft_model.model, "embed_input_ids")
        ):
            orig_embed_input_ids = self.draft_model.model.embed_input_ids

            def _cast_embed_input_ids(
                input_ids: torch.Tensor,
                _orig=orig_embed_input_ids,
                _dtype=draft_dtype,
            ) -> torch.Tensor:
                return _orig(input_ids).to(_dtype)

            self.draft_model.model.embed_input_ids = _cast_embed_input_ids
        maybe_share_lm_head(
            self.draft_model,
            target_model,
            self._draft_replicated,
            self._draft_tp_matches_target,
            force_share=self._force_share_target_embeddings,
        )

        if hasattr(self.draft_model, "get_draft_attn_causal"):
            layer_causal_list = self.draft_model.get_draft_attn_causal()
        elif hasattr(self.draft_model.model, "get_draft_attn_causal"):
            layer_causal_list = self.draft_model.model.get_draft_attn_causal()
        else:
            raise RuntimeError("Draft model does not support get_draft_attn_causal")
        # Diagnostic override of the draft's in-block attention causality
        # (`TPU_DFLASH_DRAFT_CAUSAL=0|1`; unset keeps the checkpoint-resolved
        # value). DSpark/DFlash drafts are designed around a non-causal query
        # block, but configs with all-SWA `layer_types` resolve to causal.
        causal_override = os.environ.get("TPU_DFLASH_DRAFT_CAUSAL", "").strip().lower()
        if causal_override in ("0", "false", "no", "1", "true", "yes"):
            forced = causal_override in ("1", "true", "yes")
            logger.warning(
                "DFlash/DSpark: TPU_DFLASH_DRAFT_CAUSAL forces draft attention "
                "causal=%s (checkpoint resolved %s).",
                forced,
                list(layer_causal_list),
            )
            layer_causal_list = [forced] * len(layer_causal_list)
        else:
            logger.info(
                "DFlash/DSpark: draft attention causal per layer = %s.",
                list(layer_causal_list),
            )

        want_decode_only_draft = os.environ.get(
            "TPU_BATCHED_RPA_DECODE_ONLY_DRAFT", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        draft_dcp_size = getattr(
            self.vllm_config.parallel_config, "decode_context_parallel_size", 1
        )
        can_decode_only_draft = False
        if want_decode_only_draft:
            draft_impls = []
            for layer in self.draft_model.model.layers:
                sub_attn = getattr(layer, "self_attn", None)
                attn_obj = (
                    getattr(sub_attn, "attn", None) if sub_attn is not None else None
                )
                if attn_obj is not None:
                    draft_impls.append(attn_obj.impl)
            can_decode_only_draft = bool(draft_impls) and all(
                isinstance(impl, PallasBatchedRPAAttentionBackendImpl)
                and getattr(impl, "decode_query_size", 1) >= self.block_size
                and (draft_dcp_size <= 1 or impl.sliding_window is not None)
                for impl in draft_impls
            )
            if can_decode_only_draft:
                logger.info(
                    "DFlash/DSpark: TPU_BATCHED_RPA_DECODE_ONLY_DRAFT=1 armed "
                    "(%d draft layers bypass lax.cond & dead RPAm schedule).",
                    len(draft_impls),
                )

        with set_vllm_model_wrapper_context(
            mesh=self.runner.mesh, vllm_config=self.vllm_config
        ):
            for i, layer in enumerate(self.draft_model.model.layers):
                sub_attn = getattr(layer, "self_attn", None)
                attn_obj = (
                    getattr(sub_attn, "attn", None) if sub_attn is not None else None
                )
                if attn_obj is None:
                    continue
                attn_impl = attn_obj.impl
                if isinstance(attn_impl, PallasAttentionBackendImpl):
                    attn_impl.layer_idx = i
                    attn_impl.use_causal_mask = layer_causal_list[i]
                    if can_decode_only_draft:
                        attn_impl.decode_only = True
                    attn_impl.initialize_kernel(attn_obj)

        self._static_attn_tensors_cache.clear()
        self._init_fp8_fc()
        self._init_fused_kv_weight_t()
        self._init_direct_kv_write()

    def _init_direct_kv_write(self) -> None:
        """Pre-register opt-in ``TPU_DFLASH_DIRECT_KV_WRITE=1`` Pallas op outside
        ``torch.compile`` (default OFF; replaces Lx sw=1 RPA launches)."""
        from vllm_torchtpu.spec_decode.dflash_direct_kv_write import (
            dflash_direct_kv_write_enabled,
            register_dspark_direct_kv_write_op,
        )

        self._direct_kv_write_handle = None
        if not dflash_direct_kv_write_enabled() or self.draft_model is None:
            return
        layers = getattr(getattr(self.draft_model, "model", None), "layers", None)
        if not layers:
            return
        with set_vllm_model_wrapper_context(
            mesh=self.runner.mesh, vllm_config=self.vllm_config
        ):
            handle = register_dspark_direct_kv_write_op(list(layers))
        if handle is not None:
            self._direct_kv_write_handle = handle
            logger.info(
                "DFlash/DSpark: TPU_DFLASH_DIRECT_KV_WRITE armed "
                "(layers=%d, k_scales=%s, v_scales=%s).",
                handle.num_layers,
                handle.k_scales,
                handle.v_scales,
            )

    @staticmethod
    def _quantize_kn_fp8_per_channel(
        w_kn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a canonical ``[K, N]`` BF16/FP32 weight to per-output-channel
        ``float8_e4m3fn[K, N]`` + ``float32[N]`` scale."""
        with torch.no_grad():
            w_f32 = w_kn.detach().to(torch.float32)
            amax = w_f32.abs().amax(dim=0)
            w_scale = torch.where(
                amax > 0.0, amax * (1.0 / 448.0), torch.ones_like(amax)
            )
            w_inv = torch.where(
                amax > 0.0, 448.0 / amax, torch.zeros_like(amax)
            )
            w_q = torch.clamp(w_f32 * w_inv.unsqueeze(0), -448.0, 448.0).to(
                torch.float8_e4m3fn
            )
            return w_q.contiguous(), w_scale.contiguous()

    def _init_fp8_fc(self) -> None:
        """Opt-in per-block per-output-channel FP8 `fc` aux-hidden projector
        (`TPU_DFLASH_FC_FP8=1`, default OFF).

        Quantizes `draft_model.model.fc.weight` once at load time into per-aux-layer
        `float8_e4m3fn[H, H_draft]` blocks (plus `float32[H_draft]` scales) and
        releases the BF16 `fc.weight`, freeing +335.5 MiB/core HBM,
        eliminating `torch.cat` (5x DUS) on both Decode and SP Prefill, and halving
        `fc` weight HBM traffic with zero collectives / zero SC3 risk.
        """
        self._use_fp8_fc = False
        self._fp8_fc_w_blocks = None
        self._fp8_fc_w_scales = None
        self._fp8_fc_op_mod = None
        if os.environ.get("TPU_DFLASH_FC_FP8", "0").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return
        if (
            self.draft_model is None
            or callable(
                getattr(self.draft_model, "tpu_precompute_and_store_context_kv", None)
            )
            or getattr(type(self.draft_model), "owns_context_kv", False)
        ):
            return
        self_model = getattr(self.draft_model, "model", None)
        if self_model is None or not getattr(self_model, "use_aux_hidden_state", True):
            return
        fc = getattr(self_model, "fc", None)
        if fc is None or getattr(fc, "bias", None) is not None:
            return
        qm = getattr(fc, "quant_method", None)
        if qm is not None and type(qm).__name__ not in (
            "UnquantizedLinearMethod",
            "VllmUnquantizedLinearMethod",
        ):
            return
        weight = getattr(fc, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or weight.device.type != "tpu"
        ):
            return
        flipped = bool(getattr(fc, WEIGHT_FLIPPED_ATTR, False))
        in_dim = int(weight.shape[0] if flipped else weight.shape[1])
        out_dim = int(weight.shape[1] if flipped else weight.shape[0])
        num_aux = max(1, len(self._target_layer_ids))
        if (
            in_dim % 128 != 0
            or out_dim % 128 != 0
            or in_dim % num_aux != 0
            or (in_dim // num_aux) % 128 != 0
        ):
            return
        from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op

        fp8_linear_op.register_fp8_linear_ops()
        self._fp8_fc_op_mod = fp8_linear_op
        block_k = in_dim // num_aux
        w_blocks: list[torch.Tensor] = []
        w_scales: list[torch.Tensor] = []
        for bi in range(num_aux):
            s0 = bi * block_k
            s1 = s0 + block_k
            w_blk_kn = (
                weight[s0:s1, :]
                if flipped
                else weight[:, s0:s1].transpose(0, 1)
            )
            wq, wsc = self._quantize_kn_fp8_per_channel(w_blk_kn)
            w_blocks.append(wq)
            w_scales.append(wsc)
        self._fp8_fc_w_blocks = w_blocks
        self._fp8_fc_w_scales = w_scales
        # Release the original replicated BF16 fc.weight (671.1 MB on Ergo-dspark)
        # so the freed HBM immediately expands KV cache capacity.
        orig_mb = weight.numel() * weight.element_size() / 1e6
        fc.weight = torch.nn.Parameter(
            torch.empty((0,), dtype=weight.dtype, device=weight.device),
            requires_grad=False,
        )
        kept_mb = sum(
            t.numel() * t.element_size() / 1e6 for t in self._fp8_fc_w_blocks
        )
        self._use_fp8_fc = True
        logger.info(
            "DFlash/DSpark: TPU_DFLASH_FC_FP8=1 armed (blocks=%d x [%d,%d], "
            "sp_aux=%s, %.1f MB -> %.1f MB, freed %.1f MB/core).",
            len(self._fp8_fc_w_blocks),
            block_k,
            out_dim,
            self._target_sp_aux_sharded,
            orig_mb,
            kept_mb,
            orig_mb - kept_mb,
        )

    def _apply_fp8_fc_blocks(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        """Apply per-aux-layer FP8 `fc` blocks with FP32 accumulation and zero
        `torch.cat` when given a tuple/list of aux hidden states."""
        assert self._fp8_fc_w_blocks is not None
        assert self._fp8_fc_w_scales is not None
        fp8_op = self._fp8_fc_op_mod
        assert fp8_op is not None
        if isinstance(hidden_states, (list, tuple)) and len(hidden_states) == len(
            self._fp8_fc_w_blocks
        ):
            chunks = hidden_states
            out_dtype = hidden_states[0].dtype
        else:
            flat = (
                hidden_states[0]
                if isinstance(hidden_states, (list, tuple)) and len(hidden_states) == 1
                else (
                    torch.cat(hidden_states, dim=-1)
                    if isinstance(hidden_states, (list, tuple))
                    else hidden_states
                )
            )
            out_dtype = flat.dtype
            block_k = int(self._fp8_fc_w_blocks[0].shape[0])
            chunks = [
                flat[:, i * block_k : (i + 1) * block_k]
                for i in range(len(self._fp8_fc_w_blocks))
            ]
        acc: torch.Tensor | None = None
        for h_i, w_i, w_sc_i in zip(
            chunks, self._fp8_fc_w_blocks, self._fp8_fc_w_scales
        ):
            h_bf16 = h_i if h_i.dtype == torch.bfloat16 else h_i.to(torch.bfloat16)
            x_q, x_sc = fp8_op.quantize_fp8_activations(h_bf16.contiguous())
            part = fp8_op.prequantized_fp8_matmul_f32(x_q, x_sc, w_i, w_sc_i)
            acc = part if acc is None else (acc + part)
        assert acc is not None
        return acc.to(out_dtype)

    def _init_fused_kv_weight_t(self) -> None:
        """Build / cache canonical `(k, n)` `_fused_kv_weight_t` once at load.

        If `VllmUnquantizedLinearMethod` flipped each draft layer's
        `qkv_proj.weight` to `[hidden, q_size + 2 * kv_size]` (`WEIGHT_FLIPPED_ATTR`),
        upstream `DFlashQwen3Model._build_context_kv_buffers` slices dim 0
        (`qkv_proj.weight[q_size:]`) instead of dim 1 and corrupts `_fused_kv_weight`.
        Reconstruct the canonical `[hidden, L * 2 * kv_size]` K/V projection from
        dim 1 (`qkv_proj.weight[:, q_size:]`) and also repair `_fused_kv_weight`.
        """
        self._fused_kv_weight_t = None
        if self.draft_model is None:
            return
        self_model = getattr(self.draft_model, "model", None)
        if self_model is None:
            return

        use_tpu_linear = os.environ.get("TPU_DFLASH_TPU_LINEAR", "1").lower() not in (
            "0",
            "false",
            "no",
        )
        layers = getattr(self_model, "layers", None) or []
        layers_attn = [getattr(layer, "self_attn", None) for layer in layers]
        if layers_attn and all(
            attn is not None
            and hasattr(attn, "q_size")
            and getattr(getattr(attn, "qkv_proj", None), WEIGHT_FLIPPED_ATTR, False)
            and isinstance(getattr(attn.qkv_proj, "weight", None), torch.Tensor)
            and attn.qkv_proj.weight.ndim == 2
            and attn.qkv_proj.weight.dtype
            in (torch.bfloat16, torch.float16, torch.float32)
            for attn in layers_attn
        ):
            kv_t = torch.cat(
                [attn.qkv_proj.weight[:, attn.q_size :] for attn in layers_attn], dim=1
            ).contiguous()
            # Repair model._fused_kv_weight in [out, in] layout too so any
            # non-matmul consumer or TPU_DFLASH_TPU_LINEAR=0 sees valid shapes.
            self_model._fused_kv_weight = kv_t.transpose(0, 1).contiguous()
            if use_tpu_linear:
                self._fused_kv_weight_t = kv_t
                logger.info(
                    "DFlash/DSpark: built canonical fused context-KV weight %s "
                    "(reconstructed from flipped qkv_proj, %.1f MB/rank).",
                    list(kv_t.shape),
                    kv_t.numel() * kv_t.element_size() / 1e6,
                )
            return

        if not use_tpu_linear:
            return
        fused_kv = getattr(self_model, "_fused_kv_weight", None)
        if (
            isinstance(fused_kv, torch.Tensor)
            and fused_kv.ndim == 2
            and fused_kv.is_floating_point()
        ):
            self._fused_kv_weight_t = fused_kv.transpose(0, 1).contiguous()

    def _load_draft_model(self) -> None:
        logger.info("Loading DFlash draft model...")
        model_loader = get_model_loader(self.vllm_config.load_config)
        draft_tp1_ctx = (
            _force_draft_tp1() if self._draft_replicated else contextlib.nullcontext()
        )
        draft_vllm_config = copy.copy(self.vllm_config)
        if self._draft_replicated and not self._draft_tp_matches_target:
            disable_ep_weight_filter_for_replicated_draft(draft_vllm_config)
        draft_model_config = copy.copy(self.speculative_config.draft_model_config)
        draft_model_config.runner_type = "draft"
        # Resolve the draft's own quantization config so target-only quant
        # configs (e.g. Ergo-mxfp8 VllmMxFp8Config) never leak into BF16 draft
        # model loaders or layer constructors. For unquantized BF16 drafts,
        # attach TPU-native VllmUnquantizedConfig ("tpu-unquantized") so draft
        # linears use canonical (k, n) matmuls and honor QUANTIZE_ON_LOAD_PREFIXES
        # (e.g. o_proj,gate_up_proj,down_proj) while keeping qkv_proj unquantized
        # for _fused_kv_weight. Disable via TPU_DFLASH_TPU_LINEAR=0.
        if hasattr(draft_model_config, "quantization"):
            from vllm.model_executor.models.utils import get_draft_quant_config

            use_tpu_linear = (
                draft_model_config.quantization is None
                and os.environ.get("TPU_DFLASH_TPU_LINEAR", "1").lower()
                not in ("0", "false", "no")
            )
            if use_tpu_linear:
                from vllm_torchtpu.layers.adapter.quantization.configs import (
                    should_quantize_on_load,
                )

                if should_quantize_on_load("model.layers.0.self_attn.qkv_proj"):
                    logger.warning(
                        "DFlash/DSpark requires unquantized qkv_proj for fused "
                        "context KV projection; QUANTIZE_ON_LOAD_PREFIXES matched "
                        "qkv_proj, so falling back to stock unquantized draft "
                        "linears (use o_proj,gate_up_proj,down_proj instead)."
                    )
                    use_tpu_linear = False
            if use_tpu_linear:
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedConfig,
                )
                from vllm_torchtpu.layers.core.quant_methods import (
                    UNQUANTIZED,
                    get_tpu_quant_method,
                )

                VllmUnquantizedConfig.set_configs(draft_vllm_config)
                draft_spec_model_config = copy.copy(draft_model_config)
                draft_spec_model_config.quantization = get_tpu_quant_method(UNQUANTIZED)
                draft_spec_config = copy.copy(self.speculative_config)
                draft_spec_config.draft_model_config = draft_spec_model_config
                draft_vllm_config.speculative_config = draft_spec_config
                draft_vllm_config.quant_config = get_draft_quant_config(
                    draft_vllm_config
                )
                logger.info(
                    "DFlash/DSpark: attached TPU-native unquantized config "
                    "(%s) to BF16 draft model.",
                    type(draft_vllm_config.quant_config).__name__,
                )
            else:
                draft_vllm_config.quant_config = get_draft_quant_config(
                    self.vllm_config
                )
        _apply_draft_rope_override(draft_model_config.hf_config)
        with (
            set_model_tag("dflash_head"),
            set_vllm_model_wrapper_context(mesh=self.runner.mesh),
            set_current_vllm_config(draft_vllm_config),
            draft_tp1_ctx,
        ):
            self.draft_model = model_loader.load_model(
                vllm_config=draft_vllm_config,
                model_config=draft_model_config,
            )

    def _max_chunk_reqs(self) -> int:
        """Most requests one draft chunk holds.

        A most-model-len chunk holds up to num_reqs_most_model_len requests
        (> num_reqs_max_model_len), and the EP-DP lockstep bucket is sized
        from the DP-wide max of the same per-chunk counts.
        """
        runner = self.runner
        return max(runner.num_reqs_max_model_len, runner.num_reqs_most_model_len or 0)

    def _draft_token_paddings(self) -> list[int]:
        """Draft-forward buckets: the runner's token buckets, doubled past
        the largest until a full chunk of `block_size` blocks fits.

        The target's buckets stop at max_num_batched_tokens, but the draft
        forward is num_reqs * block_size tokens: the scheduler does not
        charge drafting slots for these methods, so a request
        scheduled fewer than block_size tokens still drafts a full block,
        and a step's draft can outgrow the largest target bucket.
        """
        paddings = list(self.runner.num_tokens_paddings)
        max_draft_tokens = self._max_chunk_reqs() * self.block_size
        while paddings[-1] < max_draft_tokens:
            paddings.append(min(paddings[-1] * 2, max_draft_tokens))
        return paddings

    def _configured_draft_token_paddings(self) -> list[int] | None:
        """Opt-in ``TPU_DFLASH_DRAFT_TOKEN_PADDINGS`` (default unset/off).

        Decouples the 5-layer draft-forward padding buckets from the 64-layer
        target model's ``num_tokens_paddings`` (e.g., target verify buckets are
        multiples of ``K+1=9`` while DSpark draft runs at ``block_size=8``, so
        shared buckets leave huge gaps ``8 -> 72 -> 144 -> 216`` and push
        ``B=10..16`` above ``TPU_DSPARK_SMALL_ALL_REDUCE_MAX_ROWS=128``).

        Set to ``auto`` for dense ``block_size``-aligned buckets up to
        ``_max_chunk_reqs() * block_size``, or a comma-separated list of
        positive multiples of ``block_size`` (e.g. ``8,16,24,32,48,64,96,128``).
        """
        raw = os.environ.get("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "").strip().lower()
        if raw in ("", "0", "off", "false", "no"):
            return None
        bs = self.block_size
        max_chunk_tokens = self._max_chunk_reqs() * bs
        if raw == "auto":
            req_counts = (
                1,
                2,
                3,
                4,
                6,
                8,
                10,
                12,
                16,
                20,
                24,
                32,
                48,
                64,
                96,
                128,
                192,
                256,
            )
            buckets = [r * bs for r in req_counts if bs <= r * bs <= max_chunk_tokens]
        else:
            parsed: list[int] = []
            for tok in raw.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                val = int(tok)
                if val < bs or val % bs != 0:
                    raise ValueError(
                        f"TPU_DFLASH_DRAFT_TOKEN_PADDINGS entry {val} must be "
                        f"a positive multiple of block_size={bs}"
                    )
                parsed.append(val)
            if not parsed:
                return None
            buckets = sorted({b for b in parsed if b <= max_chunk_tokens})
        if not buckets or buckets[-1] < max_chunk_tokens:
            runner_aligned = [
                b
                for b in self._draft_token_paddings()
                if (not buckets or b > buckets[-1])
                and b % bs == 0
                and b <= max_chunk_tokens
            ]
            buckets.extend(runner_aligned)
            if not buckets or buckets[-1] < max_chunk_tokens:
                buckets.append(max_chunk_tokens)
        return buckets

    def draft_forward_buckets(self) -> list[int]:
        """Buckets a draft forward runs at: a full block up to a full chunk
        (see _max_chunk_reqs).

        Filters to multiples of ``self.block_size`` when available so
        target-only verify buckets (e.g. ``9, 18, 36`` for ``K+1=9`` when
        DSpark runs ``block_size=8``) never trigger an invalid partial-block
        draft forward during serving or precompile.
        """
        custom = self._configured_draft_token_paddings()
        if custom is not None:
            return custom
        max_draft_tokens = self._get_padded_len(
            self._max_chunk_reqs() * self.block_size
        )
        paddings = self._draft_token_paddings()
        aligned = [
            b
            for b in paddings
            if self.block_size <= b <= max_draft_tokens and b % self.block_size == 0
        ]
        if aligned:
            return aligned
        return [b for b in paddings if self.block_size <= b <= max_draft_tokens]

    def _get_padded_len(self, target_len: int) -> int:
        custom = self._configured_draft_token_paddings()
        if custom is not None:
            for p in custom:
                if p >= target_len:
                    return p
            raise RuntimeError(
                f"DFlash draft forward of {target_len} tokens exceeds the largest "
                f"configured draft bucket {custom[-1]}"
            )
        paddings = self._draft_token_paddings()
        for p in paddings:
            if p >= target_len and p % self.block_size == 0:
                return p
        for p in paddings:
            if p >= target_len:
                return p
        # A chunk never holds more than _max_chunk_reqs requests; an
        # unpadded length would compile a new draft program mid-serving.
        raise RuntimeError(
            f"DFlash draft forward of {target_len} tokens exceeds the largest "
            f"draft bucket {paddings[-1]}"
        )

    def _build_attn_metadata_for_draft(
        self,
        *,
        num_reqs: int,
        start_index: int,
        use_max_model_len: bool,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
        position_ids_override: torch.Tensor | None,
        padded_num_reqs: int,
    ) -> dict:
        """Build the draft layers' attention metadata. The real path and
        the dummies share this so they dispatch the identical programs.
        No mamba fields: DFlash drafters are attention-only."""
        runner = self.runner
        assert self._draft_attn_layer_names is not None, (
            "load_model() must run before draft attention metadata is built"
        )
        saved_ctx = runner._attn_metadata_builder_ctx
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=start_index,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=position_ids_override,
        )
        try:
            # Only the draft layers' KV cache groups. The full build walks
            # every group in the deployment and we would discard all but
            # these — see `build_attention_metadata_for_layers`.
            return runner.build_attention_metadata_for_layers(
                self._draft_attn_layer_names, padded_num_reqs
            )
        finally:
            runner._attn_metadata_builder_ctx = saved_ctx

    def _build_draft_attn_metadata(
        self,
        chunk: DraftChunkInputs,
        num_tokens_padded: int,
        seq_lens: torch.Tensor,
    ) -> dict:
        """
        Construct attention metadata for DFlash draft forward.
        Scales query boundaries and request token distribution to block_size.
        """
        chunk_ctx = chunk.attn_ctx
        # `num_tokens_padded` is a bucket of at least one full block.
        padded_num_reqs = num_tokens_padded // self.block_size
        query_start_loc, request_distribution = self._get_static_attn_tensors(
            padded_num_reqs
        )
        # num_reqs must be the REAL request count: the staging walk copies
        # exactly ctx.num_reqs block-table rows, and rows beyond the live
        # batch hold departed requests' freed block ids. With the real
        # count, padding rows stage as zeros -> the null block.
        return self._build_attn_metadata_for_draft(
            num_reqs=chunk.num_reqs,
            start_index=chunk.start_index,
            use_max_model_len=chunk_ctx.use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=chunk_ctx.position_ids_override,
            padded_num_reqs=padded_num_reqs,
        )

    def _prepare_dflash_inputs(
        self,
        chunk: DraftChunkInputs,
        next_tokens_device: torch.Tensor | None = None,
        device_seed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepares input_ids and positions tensors for DFlash draft execution.

        Each request block is formatted as:
          input_ids: [base_token, MASK_TOKEN, ..., MASK_TOKEN]  (len = block_size)
          positions: [base_pos, base_pos+1, ..., base_pos+K]    (len = block_size)

        The base token is the last verified token from the target model.
        """
        # 1. Calculate static padded shapes
        num_reqs = chunk.num_reqs
        # The live count the compiled builders mask with.
        num_reqs_device = self._chunk_num_reqs_device(chunk)
        block_size = self.block_size
        total_draft_tokens = num_reqs * block_size

        # Round up to the nearest static padded length to avoid XLA recompilation
        if self._dp_lockstep_sharded():
            # EP-DP lockstep: every rank must emit identical collective
            # shapes, and num_reqs is rank-local. Pad to the step's DP-wide
            # max per-chunk request count, coordinated by the same
            # all-reduce that sizes the target bucket
            # (`_dp_coordinated_step`); run_dp_dummy_draft replays the same
            # shape on idle ranks.
            # A shortfall would silently truncate draft inputs via negative
            # F.pad; dp_lockstep_num_reqs fails loudly instead.
            padded_len = self._dp_draft_bucket(num_reqs)
        else:
            padded_len = self._get_padded_len(total_draft_tokens)

        query_start_loc_device = chunk.attn_ctx.query_start_loc
        position_ids_device = chunk.position_ids
        if position_ids_device.dim() > 1:
            position_ids_device = position_ids_device[0]

        # Route to the appropriate pre-compiled XLA Graph
        if next_tokens_device is not None:
            # No spec metadata means nothing was verified this step, so every
            # request anchors on the prompt-chunk path.
            draft_lengths = chunk.draft_lengths
            if draft_lengths is None:
                draft_lengths = self._zero_draft_lengths(num_reqs)
            input_ids, positions, seq_lens = self._tpu_build_dflash_inputs_next_tokens(
                next_tokens_device,
                query_start_loc_device,
                position_ids_device,
                draft_lengths,
                num_reqs_device,
                block_size,
                padded_len,
                self.mask_token_id,
                INVALID_TOKEN_ID,
            )
        elif device_seed is not None:
            input_ids, positions, seq_lens = self._tpu_build_dflash_inputs_seed(
                device_seed,
                query_start_loc_device,
                position_ids_device,
                num_reqs_device,
                block_size,
                padded_len,
                self.mask_token_id,
            )
        else:
            raise RuntimeError(
                "DFlash propose called without next_tokens_device or device_seed. "
                "This drafter is designed strictly for the fused device path."
            )

        return input_ids, positions, seq_lens

    def _zero_draft_lengths(self, num_reqs: int) -> torch.Tensor:
        """Cached all-zero `draft_lengths` for a chunk without spec
        metadata, padded like the real tensor so both share one program."""
        from vllm_torchtpu.runner.tpu_runner import (
            _get_padded_num_reqs_with_upper_limit,
        )

        padded_num_reqs = _get_padded_num_reqs_with_upper_limit(
            num_reqs, self.runner.max_num_reqs
        )
        zeros = self._zero_draft_lengths_cache.get(padded_num_reqs)
        if zeros is None:
            zeros = torch.zeros(
                padded_num_reqs, dtype=torch.int32, device=self.runner.device
            )
            self._zero_draft_lengths_cache[padded_num_reqs] = zeros
        return zeros

    def _build_draft_layer_metadata(
        self,
        attn_metadata: dict[str, AttentionMetadata],
    ) -> tuple[AttentionMetadata, ...]:
        """Per-layer metadata for the draft's KV write, in layer order.

        `attn_metadata` is the *target's* full per-layer dict, so a draft layer
        that fails to resolve must raise rather than fall back to an arbitrary
        entry: the first entry is whichever layer hashed first — plausibly a
        mamba group, whose block table indexes a different block size. Writing
        the draft's KV through it would corrupt the cache silently instead of
        failing.
        """
        if hasattr(self.draft_model, "get_draft_kv_cache_layer_names"):
            layer_names = self.draft_model.get_draft_kv_cache_layer_names()
        else:
            assert self.draft_model is not None
            layer_names = [
                getattr(layer.self_attn.attn, "layer_name", None)
                for layer in self.draft_model.model.layers
            ]
        draft_md_list = []
        for layer_name in layer_names:
            md = attn_metadata.get(layer_name) if layer_name else None
            if md is None:
                raise RuntimeError(
                    f"No attention metadata for draft layer {layer_name!r}; "
                    "the draft layers must own a KV cache group of their own."
                )
            draft_md_list.append(md)
        return tuple(draft_md_list)

    @staticmethod
    def _require_aux_hidden_states(chunk: DraftChunkInputs) -> None:
        if not chunk.aux_hidden_states:
            raise RuntimeError(
                "DFlash context KV update requires non-empty target "
                "aux_hidden_states; ensure the target model returns auxiliary "
                "hidden states for the configured target_layer_ids."
            )

    @staticmethod
    def _apply_draft_kv_scales(draft_attn_layers: list) -> None:
        """Give draft attention layers their own fp8 KV-cache scales.

        A quantized (fp8 e4m3, max 448) KV cache stores ``x / scale``. Draft
        layers inherit the target's default scale 1.0, but DFlash/DSpark draft
        V is huge: Ergo-dspark's context V reaches |V| ~ 1.5e5 (rms 2.5e3 to
        1.9e4 across its 5 layers), so every draft V saturates. Acceptance then
        collapses to ~1 with no error. Because e4m3 is floating point, a large
        scale costs no relative precision; it only flushes |x| < scale * 2**-9.

        ``TPU_DFLASH_DRAFT_V_SCALE`` / ``TPU_DFLASH_DRAFT_K_SCALE``: one float,
        or a comma list with one float per draft layer. Defaults are V=1024 and
        K=1 (K is RMS-normalized by k_norm). A layer that already carries a
        non-default checkpoint scale keeps it. No-op for unquantized KV caches.
        """
        if not draft_attn_layers:
            return
        impl0 = getattr(draft_attn_layers[0], "impl", None)
        if not getattr(impl0, "kv_cache_quantized_dtype", None):
            return

        def _parse(env: str, default: str) -> list[float]:
            raw = os.environ.get(env, default).strip() or default
            vals = [float(x) for x in raw.split(",") if x.strip()]
            if len(vals) == 1:
                vals = vals * len(draft_attn_layers)
            if len(vals) != len(draft_attn_layers) or any(v <= 0 for v in vals):
                raise ValueError(
                    f"{env}={raw!r}: expected one positive float or "
                    f"{len(draft_attn_layers)} comma-separated positive floats."
                )
            return vals

        k_scales = _parse("TPU_DFLASH_DRAFT_K_SCALE", "1")
        v_scales = _parse("TPU_DFLASH_DRAFT_V_SCALE", "1024")
        applied = []
        for attn, ks, vs in zip(draft_attn_layers, k_scales, v_scales, strict=True):
            for attr, val in (("k", ks), ("v", vs)):
                cur = getattr(attn, f"_{attr}_scale_float", 1.0)
                if cur not in (None, 1.0):
                    continue  # checkpoint-provided scale wins
                setattr(attn, f"_{attr}_scale_float", float(val))
                t = getattr(attn, f"_{attr}_scale", None)
                if isinstance(t, torch.Tensor):
                    with torch.no_grad():
                        t.fill_(float(val))
            applied.append(
                (
                    getattr(attn, "layer_name", "?"),
                    attn._k_scale_float,
                    attn._v_scale_float,
                )
            )
        logger.warning(
            "DFlash/DSpark: fp8 KV cache -- draft per-layer (k_scale, v_scale): %s",
            applied,
        )

    @contextlib.contextmanager
    def _draft_kv_write_sw1(self):
        """Temporarily narrow each draft layer's RPA `sliding_window` to 1
        during context KV writes so RPA skips all past KV pages while still
        writing every new K/V token bit-identically (disable via
        `TPU_DFLASH_KV_WRITE_SW1=0`)."""
        if os.environ.get("TPU_DFLASH_KV_WRITE_SW1", "1").lower() in (
            "0",
            "false",
            "no",
        ):
            yield
            return
        draft_model = self.draft_model
        layers = getattr(getattr(draft_model, "model", None), "layers", None)
        if not layers:
            yield
            return
        saved: list[tuple[object, int | None]] = []
        for layer in layers:
            attn_obj = getattr(getattr(layer, "self_attn", None), "attn", None)
            attn_impl = getattr(attn_obj, "impl", None)
            if attn_impl is None or not hasattr(attn_impl, "sliding_window"):
                continue
            if (
                getattr(attn_impl, "rpa_kernel_bundled", None) is not None
                or getattr(attn_impl, "dcp_world_size", 1) > 1
            ):
                continue
            orig_sw = attn_impl.sliding_window
            if orig_sw is None or orig_sw > 1:
                attn_impl.sliding_window = 1
                if not self._prebuild_sw1_kernel(attn_impl, attn_obj):
                    # Could not build the sw=1 RPA variant eagerly; never let it
                    # be built inside the traced region. Keep the full window.
                    attn_impl.sliding_window = orig_sw
                    continue
                saved.append((attn_impl, orig_sw))
        try:
            yield
        finally:
            for attn_impl, orig_sw in saved:
                attn_impl.sliding_window = orig_sw

    def _prebuild_sw1_kernel(self, attn_impl, attn_obj) -> bool:
        """Eagerly build (and cache) the `sliding_window=1` RPA kernel variant.

        `PallasAttentionBackendImpl._build_rpa_kernel` keys its kernel cache on
        `sliding_window`, so the sw=1 variant is a cache miss on first use; if
        that miss happens inside `@torch.compile` (`_tpu_precompute_and_update_kv_cache`)
        the `pallas.jax_op` construction cannot be traced. Build it here, outside
        the compiled region, with the exact arguments `forward` passes.
        Returns False when the impl cannot be prepared (caller keeps full window).
        """
        prepared = getattr(self, "_sw1_prepared_impls", None)
        if prepared is None:
            prepared = self._sw1_prepared_impls = set()
        if id(attn_impl) in prepared:
            return True
        build = getattr(attn_impl, "_build_rpa_kernel", None)
        if build is None:
            prepared.add(id(attn_impl))
            return True
        try:
            quantized = bool(getattr(attn_impl, "kv_cache_quantized_dtype", None))
            build(
                None,
                getattr(attn_obj, "_k_scale_float", None) if quantized else None,
                getattr(attn_obj, "_v_scale_float", None) if quantized else None,
                skip_kv_update=getattr(attn_impl, "kv_sharing_target_layer_name", None)
                is not None,
                use_pcp_streaming=False,
                cp_kv_cache_interleave_size=0,
                block_major=getattr(attn_impl, "_bm_kernel", False),
            )
        except Exception as e:  # pragma: no cover - defensive, logged once
            logger.warning(
                "DFlash/DSpark: could not prebuild sliding_window=1 RPA kernel "
                "(%s: %s); context-KV writes keep the full draft window.",
                type(e).__name__,
                e,
            )
            return False
        prepared.add(id(attn_impl))
        return True

    def _prepare_sw1_layer_mask(self) -> tuple[bool, ...]:
        """Prebuild ``sliding_window=1`` RPA kernels outside ``torch.compile``
        and return a static per-layer bool tuple for the fused ctx+draft graph.

        Always leaves every layer's ``sliding_window`` at its original value on
        return so the draft-read half of the fused graph sees the full window.
        """
        layers = getattr(getattr(self.draft_model, "model", None), "layers", None)
        if not layers:
            return ()
        if os.environ.get("TPU_DFLASH_KV_WRITE_SW1", "1").lower() in (
            "0",
            "false",
            "no",
        ):
            return (False,) * len(layers)
        mask: list[bool] = []
        for layer in layers:
            attn_obj = getattr(getattr(layer, "self_attn", None), "attn", None)
            attn_impl = getattr(attn_obj, "impl", None)
            if (
                attn_impl is None
                or not hasattr(attn_impl, "sliding_window")
                or getattr(attn_impl, "rpa_kernel_bundled", None) is not None
                or getattr(attn_impl, "dcp_world_size", 1) > 1
            ):
                mask.append(False)
                continue
            orig_sw = attn_impl.sliding_window
            if orig_sw is None or orig_sw > 1:
                attn_impl.sliding_window = 1
                try:
                    ok = self._prebuild_sw1_kernel(attn_impl, attn_obj)
                finally:
                    attn_impl.sliding_window = orig_sw
                mask.append(ok)
            else:
                mask.append(False)
        return tuple(mask)

    def _fuse_ctx_kv_enabled(self) -> bool:
        """Whether to fuse context-KV write + draft forward into one XLA graph.

        Eliminates the separate ``_tpu_precompute_and_update_kv_cache`` module
        launch and its cross-core ``barrier-cores`` stall (~385 us on TPU v7x
        TP=32). Opt-in via ``TPU_DFLASH_FUSE_CTX_KV=1`` (default off until live
        TPU verification). Disabled under EP-DP lockstep to preserve exact
        phase-ordered collective pairing with idle DP ranks, and disabled for
        custom-precompute draft models.
        """
        if os.environ.get("TPU_DFLASH_FUSE_CTX_KV", "0").strip().lower() not in (
            "1",
            "true",
            "yes",
        ):
            return False
        if self.draft_model is None:
            return False
        if self._dp_lockstep_sharded():
            return False
        if callable(
            getattr(self.draft_model, "tpu_precompute_and_store_context_kv", None)
        ) or getattr(type(self.draft_model), "owns_context_kv", False):
            return False
        return True

    def _fused_ctx_draft_pairs(self) -> list[tuple[int, int]]:
        """Bounded ``(ctx_tokens, draft_tokens)`` bucket pairs eligible for the
        fused context-KV + draft-forward graph.

        Restricts compilation to steady-state decode verify pairs (one entry per
        draft bucket up to ``TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS``, default 128;
        plus ``(b, b)`` when adaptive verification or
        ``TPU_DFLASH_FUSE_CTX_KV_TRIMMED=1`` can trim verify width into ``b``).
        Prefill chunks and larger buckets transparently fall back to the
        unfused two-graph path with zero mid-serving recompilation.
        """
        raw_max = os.environ.get("TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS", "128").strip()
        max_ctx = int(raw_max) if raw_max else 128
        ctx_cap = self._ctx_kv_max_tokens()
        if ctx_cap > 0:
            max_ctx = min(max_ctx, ctx_cap) if max_ctx > 0 else ctx_cap
        target_buckets = sorted(self.runner.num_tokens_paddings)
        draft_buckets = sorted(self.draft_forward_buckets())
        target_set = set(target_buckets)
        verify_len = int(self.speculative_config.num_speculative_tokens) + 1
        include_trimmed = bool(
            getattr(self.speculative_config, "enable_adaptive_verification", False)
        ) or os.environ.get("TPU_DFLASH_FUSE_CTX_KV_TRIMMED", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        pairs: set[tuple[int, int]] = set()
        for b in draft_buckets:
            reqs = b // self.block_size
            full_need = reqs * verify_len
            t_full = next((t for t in target_buckets if t >= full_need), None)
            if t_full is not None and (max_ctx <= 0 or t_full <= max_ctx):
                pairs.add((t_full, b))
            if include_trimmed and b in target_set and (max_ctx <= 0 or b <= max_ctx):
                pairs.add((b, b))
        return sorted(pairs)

    @staticmethod
    def _slice_ctx_kv_metadata(
        md: AttentionMetadata,
        lo: int,
        hi: int,
        sub_positions: torch.Tensor,
    ) -> AttentionMetadata:
        """Exact on-device RPA v3 metadata slice for token range ``[lo, hi)``.

        Preserves exact logical KV write offsets for every request (including
        requests that start before ``lo`` and/or continue past ``hi``) and
        compacts out requests with 0 tokens in ``[lo, hi)`` so RPA v3 never
        sees a zero-query active request.
        """
        assert md.query_start_loc is not None
        assert md.seq_lens is not None
        assert md.block_tables is not None
        assert md.request_distribution is not None
        orig_cu = md.query_start_loc
        orig_kv = md.seq_lens
        orig_bt = md.block_tables
        orig_rd = md.request_distribution
        dev = orig_cu.device
        width = hi - lo
        r_count = orig_kv.shape[0]

        r_start = orig_cu[:-1]
        r_end = orig_cu[1:]
        s_start = (r_start - lo).clamp(0, width)
        s_end = (r_end - lo).clamp(0, width)
        q_s = s_end - s_start
        # Tokens belonging to request r that fall strictly AFTER `hi`.
        own_after = (r_end - torch.maximum(r_start, r_end.clamp(max=hi))).clamp(min=0)
        kv_s = orig_kv - own_after

        r_idx = torch.arange(r_count, dtype=torch.int32, device=dev)
        active = (r_idx < orig_rd[2]) & (q_s > 0)
        n_active = active.sum(dtype=torch.int32)
        order = torch.argsort((~active).to(torch.int32), stable=True)

        zero_r = torch.zeros_like(q_s)
        q_comp = torch.where(active[order], q_s[order], zero_r)
        cu_comp = torch.cat(
            [
                torch.zeros((1,), dtype=torch.int32, device=dev),
                torch.cumsum(q_comp, dim=0, dtype=torch.int32),
            ]
        )
        kv_comp = torch.where(active[order], kv_s[order], zero_r)
        bt_comp = orig_bt.view(r_count, -1)[order].reshape(-1)
        # Preserve RPA decode ([0, rd[0])) and static-q / prefill-only
        # ([rd[0], rd[1])) request segments across chunk compaction. Because
        # `order` uses a stable sort, active requests stay in their original
        # segment order: decode requests with `r_idx < orig_rd[0]` stay in
        # `[0, n_dec_active)` with `1 <= q_s <= orig_q <= decode_query_size`,
        # routing piggybacked decode requests on Chunk 0 to fast RPAd instead
        # of slow RPAm. If any middle-segment request (`[orig_rd[0], orig_rd[1])`)
        # straddles `lo` or `hi` (altering its static q_len / kv==q invariant),
        # demote the middle segment to MIXED (`n_pref_end = n_dec_active`).
        in_dec = active & (r_idx < orig_rd[0])
        n_dec_active = in_dec.sum(dtype=torch.int32)
        in_mid = active & (r_idx >= orig_rd[0]) & (r_idx < orig_rd[1])
        mid_split = (in_mid & ((r_start < lo) | (r_end > hi))).any()
        n_pref_end = torch.where(
            mid_split,
            n_dec_active,
            n_dec_active + in_mid.sum(dtype=torch.int32),
        )
        rd_comp = torch.stack([n_dec_active, n_pref_end, n_active]).to(torch.int32)

        return AttentionMetadata(
            input_positions=sub_positions,
            block_tables=bt_comp,
            seq_lens=kv_comp,
            query_start_loc=cu_comp,
            request_distribution=rd_comp,
        )

    def _ctx_kv_max_tokens(self) -> int:
        """Maximum token width per draft ctx-KV update call (default 2048).

        Splitting target prefill steps with ``num_tokens > max_ctx`` (e.g.
        ``mbt=4096``) into ``<=2048``-token sub-chunks keeps the draft RPA
        ``sw=1`` KV write below the SparseCore stack limit while staying 100%
        bit-exact. Set ``TPU_DFLASH_CTX_KV_MAX_TOKENS=0`` to disable splitting.
        """
        raw = os.environ.get("TPU_DFLASH_CTX_KV_MAX_TOKENS", "2048").strip()
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"TPU_DFLASH_CTX_KV_MAX_TOKENS={raw!r}: expected non-negative int."
            ) from exc
        if val < 0:
            raise ValueError(
                f"TPU_DFLASH_CTX_KV_MAX_TOKENS={val}: expected non-negative int."
            )
        if val == 0:
            return 0
        paddings = getattr(self.runner, "num_tokens_paddings", None)
        if paddings:
            eligible = [int(p) for p in paddings if int(p) <= val]
            if eligible:
                return max(eligible)
        return val

    def _is_sp_sharded_aux(
        self,
        target_hidden: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        full_hidden: torch.Tensor | None = None,
    ) -> tuple[bool, int]:
        """Detect SP-sharded ``[T/TP, H]`` aux hidden states (``ERGO_SP_AUX_SHARDED=1``).

        Returns ``(is_sp_aux, full_num_tokens)``.
        """
        aux0 = (
            target_hidden[0]
            if isinstance(target_hidden, (list, tuple))
            else target_hidden
        )
        aux_rows = int(aux0.shape[0])
        pos_len = int(positions.shape[-1])
        full_tokens = int(full_hidden.shape[0]) if full_hidden is not None else pos_len
        if full_tokens <= aux_rows:
            return False, aux_rows
        try:
            tp_size = get_tensor_model_parallel_world_size()
        except Exception:
            return False, aux_rows
        if tp_size > 1 and aux_rows * tp_size == full_tokens:
            return True, full_tokens
        return False, aux_rows

    def _run_chunked_ctx_kv_update(
        self,
        target_hidden: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
        pre_projected: bool = False,
    ) -> None:
        """Run ``_tpu_precompute_and_update_kv_cache`` in ``<= _ctx_kv_max_tokens``
        exact sub-chunks when ``num_tokens`` exceeds the SC-safe ceiling."""
        aux0 = (
            target_hidden[0]
            if isinstance(target_hidden, (list, tuple))
            else target_hidden
        )
        num_tokens = int(aux0.shape[0])
        max_ctx = self._ctx_kv_max_tokens()
        if max_ctx <= 0 or num_tokens <= max_ctx:
            self._call_precompute_and_update_kv_cache(
                target_hidden,
                positions,
                draft_md_tuple,
                pre_projected=pre_projected,
            )
            return

        paddings = sorted(
            int(p) for p in getattr(self.runner, "num_tokens_paddings", [max_ctx])
        )
        for lo in range(0, num_tokens, max_ctx):
            hi = min(lo + max_ctx, num_tokens)
            width = hi - lo
            padded_w = next((p for p in paddings if p >= width), width)
            # `.clone()` gives every sub-chunk fresh storage with offset 0 so all
            # `max_ctx` slices hit ONE compiled XLA graph instead of recompiling
            # separate `as_strided` offset graphs per chunk.
            if isinstance(target_hidden, (list, tuple)):
                sub_hidden: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor = [
                    F.pad(h[lo:hi], (0, 0, 0, padded_w - width))
                    if padded_w > width
                    else h[lo:hi].clone()
                    for h in target_hidden
                ]
            else:
                sub_hidden = (
                    F.pad(target_hidden[lo:hi], (0, 0, 0, padded_w - width))
                    if padded_w > width
                    else target_hidden[lo:hi].clone()
                )
            sub_pos = (
                F.pad(positions[lo:hi], (0, padded_w - width))
                if padded_w > width
                else positions[lo:hi].clone()
            )
            md_cache: dict[int, AttentionMetadata] = {}
            sub_mds: list[AttentionMetadata] = []
            for md in draft_md_tuple:
                mid = id(md)
                if mid not in md_cache:
                    md_cache[mid] = self._slice_ctx_kv_metadata(md, lo, hi, sub_pos)
                sub_mds.append(md_cache[mid])
            self._call_precompute_and_update_kv_cache(
                sub_hidden,
                sub_pos,
                tuple(sub_mds),
                pre_projected=pre_projected,
            )

    def _update_draft_kv_cache_from_target(self, chunk: DraftChunkInputs) -> None:
        """
        Projects the target model's hidden states into the draft model's KV cache.

        This allows the draft model to maintain context without needing to run a full
        forward pass on the tokens that were just verified by the target model.
        It applies RoPE to the target's hidden states and scatters the tokens directly
        into the draft KV cache.
        """
        self._require_aux_hidden_states(chunk)

        target_hidden = chunk.aux_hidden_states
        is_sp_aux, num_tokens = self._is_sp_sharded_aux(
            target_hidden, chunk.position_ids, chunk.hidden_states
        )

        positions = chunk.position_ids
        if positions.dim() > 1:
            positions = positions[0]
        positions = positions[:num_tokens]
        draft_md_tuple = self._build_draft_layer_metadata(chunk.attn_metadata)

        with (
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.vllm_config
            ),
            self._draft_kv_write_sw1(),
        ):
            if is_sp_aux:
                sp_inputs = (
                    tuple(target_hidden)
                    if isinstance(target_hidden, (list, tuple))
                    else (target_hidden,)
                )
                projected = self._tpu_sp_project_and_gather_aux(sp_inputs)
                self._run_chunked_ctx_kv_update(
                    projected, positions, draft_md_tuple, pre_projected=True
                )
            else:
                self._run_chunked_ctx_kv_update(
                    target_hidden, positions, draft_md_tuple
                )

    def _update_context_kv(self, chunks: list[DraftChunkInputs]) -> int:
        """Update all context chunks before any draft forward (DP lockstep)."""
        for chunk in chunks:
            self._require_aux_hidden_states(chunk)
        extra_chunks = 0
        if self._dp_lockstep_sharded():
            extra_chunks = max(0, self.runner._dp_step_num_chunks - len(chunks))
        for chunk in chunks:
            self._update_draft_kv_cache_from_target(chunk)
        for _ in range(extra_chunks):
            self._dp_dummy_kv_update()
        return extra_chunks

    @torch.no_grad()
    def prepare_prefill_handoff(self) -> None:
        """Build draft context without proposing tokens on a PD producer.

        The caller must materialize cache writes before publishing the handoff.
        Missing aux states are an error here: transferring target KV alone is
        insufficient to resume DFlash/DSpark on the consumer.
        """
        chunks = self.draft_chunks
        if not chunks:
            raise RuntimeError("PD context update requires captured prefill chunks.")
        for chunk in chunks:
            aux = chunk.aux_hidden_states
            if aux is None or (isinstance(aux, (list, tuple)) and not aux):
                raise RuntimeError(
                    "PD context update requires target aux hidden states."
                )
        self._update_context_kv(chunks)

    @torch.no_grad()
    def propose(
        self,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output,
        return_device: bool = False,
        next_tokens_per_chunk: list[torch.Tensor] | None = None,
        device_seed: list[torch.Tensor] | None = None,
    ) -> list[list[int]] | list[torch.Tensor]:
        """Main execution step to propose draft tokens.

        `device_seed` is one bucketed `[rows]` tensor per chunk. With
        `return_device`, returns one `[rows, K]` tensor per chunk at the
        draft's row bucket; consumers fit or trim it (see `bucketed_drafts`).

        `sampled_token_ids`, `discard_sampled_tokens_req_indices`,
        `num_rejected_tokens_np` and `scheduler_output` are unused here: this
        drafter is strictly device-fused and seeds from `next_tokens_per_chunk`
        or `device_seed`. They stay in the signature because
        `SpeculativeDecodingManager` calls `propose` polymorphically across
        this and `Eagle3Proposer`, which does read them.
        """
        runner = self.runner
        num_reqs = runner.input_batch.num_reqs
        if num_reqs == 0:
            return []

        chunks = self.draft_chunks
        if not chunks:
            raise RuntimeError("DFlash propose called but no draft chunks captured.")

        block_size = self.block_size

        # Single-chunk fused decode fast path (`TPU_DFLASH_FUSE_CTX_KV=1`):
        # combine context-KV precompute+write and draft forward+sample into one
        # compiled XLA graph so TPU skips the inter-module `barrier-cores` stall.
        if len(chunks) == 1 and self._fuse_ctx_kv_enabled():
            chunk = chunks[0]
            self._require_aux_hidden_states(chunk)
            target_hidden = chunk.aux_hidden_states
            is_sp_aux, num_ctx = self._is_sp_sharded_aux(
                target_hidden, chunk.position_ids, chunk.hidden_states
            )
            next_tokens_device = (
                next_tokens_per_chunk[0] if next_tokens_per_chunk else None
            )
            chunk_seed = device_seed[0] if device_seed is not None else None
            input_ids, positions, seq_lens = self._prepare_dflash_inputs(
                chunk, next_tokens_device=next_tokens_device, device_seed=chunk_seed
            )
            padded_len = input_ids.shape[0]
            fused_pairs = getattr(self, "_fused_pairs_set", None)
            if fused_pairs is None:
                fused_pairs = set(self._fused_ctx_draft_pairs())
                self._fused_pairs_set = fused_pairs
            use_fused = (not is_sp_aux) and ((num_ctx, padded_len) in fused_pairs)
            draft_attn_metadata = self._build_draft_attn_metadata(
                chunk, padded_len, seq_lens
            )
            token_padding.mark_padding(chunk.num_reqs * block_size, padded_len)
            if use_fused:
                ctx_positions = chunk.position_ids
                if ctx_positions.dim() > 1:
                    ctx_positions = ctx_positions[0]
                ctx_positions = ctx_positions[:num_ctx]
                ctx_md_tuple = self._build_draft_layer_metadata(chunk.attn_metadata)
                sw1_mask = self._prepare_sw1_layer_mask()
                with (
                    set_forward_context(
                        draft_attn_metadata,
                        self.vllm_config,
                        num_tokens=padded_len,
                        num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                            padded_len
                        ),
                    ),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.vllm_config
                    ),
                    self._draft_small_all_reduce_ctx(),
                ):
                    draft_tokens_chunk, draft_aux = self._call_fused_ctx_and_draft(
                        target_hidden,
                        ctx_positions,
                        ctx_md_tuple,
                        input_ids,
                        positions,
                        block_size,
                        sw1_mask,
                    )
            else:
                self._update_context_kv(chunks)
                with (
                    set_forward_context(
                        draft_attn_metadata,
                        self.vllm_config,
                        num_tokens=padded_len,
                        num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                            padded_len
                        ),
                    ),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.vllm_config
                    ),
                    self._draft_small_all_reduce_ctx(),
                ):
                    draft_tokens_chunk, draft_aux = self._dflash_forward_and_sample(
                        input_ids, positions, block_size
                    )
            self._maybe_debug_dump(
                chunk,
                next_tokens_device,
                chunk_seed,
                input_ids,
                positions,
                seq_lens,
                draft_tokens_chunk,
                draft_attn_metadata,
            )
            draft_logits_per_chunk = [draft_tokens_chunk]
            self._observe_draft_aux(draft_aux, 0, chunk)
            if return_device:
                return draft_logits_per_chunk
            return draft_tokens_chunk.cpu().tolist()[: chunk.num_reqs]

        # EP-DP lockstep: a rank whose step produced fewer chunks than the
        # DP-group max must pad each draft phase to the group's chunk count —
        # collectives pair across ranks by emission order, and propose emits
        # ALL KV updates before ALL draft forwards, so the padding must
        # follow the same phase structure (never interleave per chunk).
        # 1. Hoist all KV cache updates across chunks to the top of propose
        extra_chunks = self._update_context_kv(chunks)

        # 2. Process each chunk
        draft_logits_per_chunk = []
        for i, chunk in enumerate(chunks):
            next_tokens_device = (
                next_tokens_per_chunk[i] if next_tokens_per_chunk else None
            )
            chunk_seed = device_seed[i] if device_seed is not None else None
            input_ids, positions, seq_lens = self._prepare_dflash_inputs(
                chunk, next_tokens_device=next_tokens_device, device_seed=chunk_seed
            )
            padded_len = input_ids.shape[0]
            draft_attn_metadata = self._build_draft_attn_metadata(
                chunk, padded_len, seq_lens
            )
            # The padding mask still describes the target's last chunk; a
            # MoE draft layer would skip real draft rows past its valid count.
            token_padding.mark_padding(chunk.num_reqs * block_size, padded_len)

            with (
                # Precomputed so set_forward_context does not run its
                # own cross-DP CPU all_reduce per draft forward; must
                # pair exactly with the idle replay's calls.
                set_forward_context(
                    draft_attn_metadata,
                    self.vllm_config,
                    num_tokens=padded_len,
                    num_tokens_across_dp=runner._dp_num_tokens_across_dp(padded_len),
                ),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.vllm_config
                ),
                self._draft_small_all_reduce_ctx(),
            ):
                draft_tokens_chunk, draft_aux = self._dflash_forward_and_sample(
                    input_ids, positions, block_size
                )

            if i == 0:
                self._maybe_debug_dump(
                    chunk,
                    next_tokens_device,
                    chunk_seed,
                    input_ids,
                    positions,
                    seq_lens,
                    draft_tokens_chunk,
                    draft_attn_metadata,
                )
            draft_logits_per_chunk.append(draft_tokens_chunk)
            self._observe_draft_aux(draft_aux, i, chunk)
        for _ in range(extra_chunks):
            self._dp_dummy_forward()

        # 3. Extract K tokens from logits
        if return_device:
            # One bucketed `[rows, K]` tensor per chunk; never sliced to the
            # live count (see `bucketed_drafts`).
            return draft_logits_per_chunk

        # Single synchronization and transfer to the host (return_device=False)
        # We transfer the ENTIRE padded tensor to CPU to avoid
        # dynamic-shape recompilations
        draft_tokens_list = []
        for logits, chunk in zip(draft_logits_per_chunk, chunks):
            logits_host = logits.cpu().tolist()
            draft_tokens_list.extend(logits_host[: chunk.num_reqs])

        return draft_tokens_list

    def _maybe_debug_dump(
        self,
        chunk: DraftChunkInputs,
        next_tokens_device,
        chunk_seed,
        input_ids,
        positions,
        seq_lens,
        draft_tokens_chunk,
        draft_attn_metadata,
    ) -> None:
        """`TPU_DFLASH_DEBUG=N`: log the first N proposals (request 0, TP rank 0).

        Host-syncs; diagnostic only. Prints target context positions/tokens,
        aux hidden-state stats, the draft query block, the drafted tokens and
        the draft KV group's attention metadata on both the context-write
        (target step) and draft-read paths.
        """
        limit = int(os.environ.get("TPU_DFLASH_DEBUG", "0") or 0)
        if limit <= 0:
            return
        count = getattr(self, "_debug_count", 0)
        if count >= limit:
            return
        self._debug_count = count + 1
        try:
            if get_tensor_model_parallel_rank() != 0:
                return
        except Exception:
            pass

        def _cpu(t, n=None):
            if t is None:
                return None
            try:
                t = t.detach().to("cpu")
                if n is not None:
                    t = t.reshape(-1)[:n]
                return t.tolist()
            except Exception as e:  # pragma: no cover
                return f"<{type(e).__name__}: {e}>"

        def _md(md):
            if md is None:
                return None
            out = {}
            for f in (
                "input_positions",
                "seq_lens",
                "query_start_loc",
                "request_distribution",
                "block_tables",
            ):
                out[f] = _cpu(getattr(md, f, None), 16)
            return out

        try:
            nq = int(chunk.query_start_loc_np[1] - chunk.query_start_loc_np[0])
            pos = chunk.position_ids
            if pos.dim() > 1:
                pos = pos[0]
            aux = chunk.aux_hidden_states or []
            aux_stats = []
            for a in aux:
                a0 = a[: min(nq, a.shape[0])].float()
                aux_stats.append(
                    (
                        round(float(a0.pow(2).mean().sqrt()), 4),
                        round(float(a0.abs().max()), 3),
                    )
                )
            layer_names = (
                self.draft_model.get_draft_kv_cache_layer_names()
                if hasattr(self.draft_model, "get_draft_kv_cache_layer_names")
                else []
            )
            ln0 = layer_names[0] if layer_names else None
            write_md = chunk.attn_metadata.get(ln0) if ln0 else None
            read_md = (
                draft_attn_metadata.get(ln0)
                if isinstance(draft_attn_metadata, dict) and ln0
                else None
            )
            bs = self.block_size
            logger.warning(
                "DSPARK_DEBUG[%d] req0 nq=%d ctx_pos=%s ctx_ids=%s next_tokens=%s "
                "seed=%s aux_rms_max=%s | draft_in_ids=%s draft_pos=%s "
                "draft_seq_len=%s drafts=%s | write_md=%s | read_md=%s",
                count,
                nq,
                _cpu(pos, nq),
                _cpu(chunk.input_ids, nq),
                _cpu(next_tokens_device[0] if next_tokens_device is not None else None),
                _cpu(chunk_seed, 1),
                aux_stats,
                _cpu(input_ids, bs),
                _cpu(positions, bs),
                _cpu(seq_lens, 1),
                _cpu(draft_tokens_chunk[0]),
                _md(write_md),
                _md(read_md),
            )
            save_dir = os.environ.get("TPU_DFLASH_DEBUG_SAVE", "").strip()
            if save_dir:
                # Offline replay bundle: lets a CPU reference draft run on the
                # exact target features and compare drafts against these.
                os.makedirs(save_dir, exist_ok=True)
                kv_pages = {}
                try:
                    bt0 = int(_cpu(getattr(read_md, "block_tables", None), 1)[0])
                    for li in range(len(self.draft_model.model.layers)):
                        attn_li = self.draft_model.model.layers[li].self_attn.attn
                        kvc = attn_li.kv_cache
                        if isinstance(kvc, (list, tuple)):
                            kvc = kvc[0]
                        kv_pages[li] = {
                            "block": bt0,
                            "shape": tuple(kvc.shape),
                            "dtype": str(kvc.dtype),
                            "page": kvc[bt0].detach().to("cpu"),
                        }
                except Exception as e:  # pragma: no cover
                    kv_pages["error"] = f"{type(e).__name__}: {e}"
                torch.save(
                    {
                        "aux": [a[:nq].detach().float().cpu() for a in aux],
                        "ctx_pos": pos[:nq].detach().cpu(),
                        "ctx_ids": chunk.input_ids[:nq].detach().cpu(),
                        "next_tokens": (
                            next_tokens_device[0].detach().cpu()
                            if next_tokens_device is not None
                            else None
                        ),
                        "seed": (
                            chunk_seed.detach().reshape(-1)[:1].cpu()
                            if isinstance(chunk_seed, torch.Tensor)
                            else chunk_seed
                        ),
                        "draft_in_ids": input_ids.reshape(-1)[:bs].detach().cpu(),
                        "draft_pos": positions.reshape(-1)[:bs].detach().cpu(),
                        "drafts": draft_tokens_chunk[0].detach().cpu(),
                        "kv_pages": kv_pages,
                        "draft_seq_len": _cpu(seq_lens, 1),
                    },
                    os.path.join(save_dir, f"dspark_dbg_{count}.pt"),
                )
        except Exception as e:  # pragma: no cover
            logger.warning("DSPARK_DEBUG failed: %s: %s", type(e).__name__, e)

    @torch.no_grad()
    def precompile(self) -> None:
        """Warm up the DFlash draft model across all padding buckets.
        Called by tpu_runner.py during _dummy_run.
        """
        if self.draft_model is None:
            return

        logger.info("Precompiling DFlash draft model buckets...")

        runner = self.runner
        # Warm every draft-forward bucket, or the first step at one compiles
        # XLA mid-serving.
        draft_buckets = set(self.draft_forward_buckets())
        target_buckets = set(runner.num_tokens_paddings)
        max_ctx = self._ctx_kv_max_tokens()
        sp_aux_sharded = bool(getattr(self, "_target_sp_aux_sharded", False))
        sp_min_tokens = int(getattr(self, "_target_sp_min_tokens", 0))
        sp_tp_size = (
            get_tensor_model_parallel_world_size() if sp_aux_sharded else 1
        )
        sp_buckets = (
            [
                int(t)
                for t in sorted(target_buckets)
                if int(t) >= sp_min_tokens and int(t) % sp_tp_size == 0
            ]
            if sp_aux_sharded and sp_tp_size > 1
            else []
        )
        sp_bucket_set = set(sp_buckets)

        with runner._precompile_timed("drafter first pass"):
            precompile_buckets = sorted(
                set(self._draft_token_paddings()) | draft_buckets
            )
            for num_tokens in precompile_buckets:
                # Precompile KV Cache Update Graph (used in both prefill and
                # decode). It runs at the target's bucket, capped at `max_ctx`
                # because larger buckets split into `<= max_ctx` sub-chunks.
                if (
                    num_tokens in target_buckets
                    and num_tokens not in sp_bucket_set
                    and (max_ctx <= 0 or num_tokens <= max_ctx)
                ):
                    self._dummy_precompute_and_update_kv_cache(
                        num_tokens=num_tokens,
                        num_reqs=runner.num_reqs_max_model_len,
                        num_blocks=runner.max_num_blocks_per_req,
                        sync=True,
                    )
                    if runner.most_model_len is not None:
                        assert runner.num_reqs_most_model_len is not None
                        assert runner.num_blocks_per_most_len_req is not None
                        self._dummy_precompute_and_update_kv_cache(
                            num_tokens=num_tokens,
                            num_reqs=runner.num_reqs_most_model_len,
                            num_blocks=runner.num_blocks_per_most_len_req,
                            sync=True,
                        )

                # Context-KV updates allow short chunks;
                # draft forward needs a full block. A PP>1 DSpark KV producer
                # never executes draft forward (only prepare_prefill_handoff).
                if (
                    getattr(runner, "_is_dspark_pd_producer", False)
                    and runner.parallel_config.pipeline_parallel_size > 1
                ):
                    continue
                if num_tokens not in draft_buckets:
                    continue

                self._dummy_draft_forward(
                    num_tokens=num_tokens, use_max_model_len=True, sync=True
                )
                if runner.most_model_len is not None:
                    self._dummy_draft_forward(
                        num_tokens=num_tokens, use_max_model_len=False, sync=True
                    )

            if sp_buckets:
                sorted_paddings = sorted(int(p) for p in runner.num_tokens_paddings)
                pre_proj_widths: set[int] = set()
                for t in sp_buckets:
                    if max_ctx <= 0 or t <= max_ctx:
                        pre_proj_widths.add(t)
                    else:
                        for lo in range(0, t, max_ctx):
                            width = min(max_ctx, t - lo)
                            padded_w = next(
                                (p for p in sorted_paddings if p >= width), width
                            )
                            pre_proj_widths.add(padded_w)
                logger.info(
                    "DFlash/DSpark: ERGO_SP_AUX_SHARDED active; precompiling "
                    "SP aux projection buckets=%s and pre-projected KV widths=%s",
                    sp_buckets,
                    sorted(pre_proj_widths),
                )
                for t in sp_buckets:
                    self._dummy_sp_project_and_gather_aux(
                        num_tokens=t, tp_size=sp_tp_size, sync=True
                    )
                for w in sorted(pre_proj_widths):
                    self._dummy_precompute_and_update_kv_cache(
                        num_tokens=w,
                        num_reqs=runner.num_reqs_max_model_len,
                        num_blocks=runner.max_num_blocks_per_req,
                        sync=True,
                        pre_projected=True,
                    )
                    if runner.most_model_len is not None:
                        assert runner.num_reqs_most_model_len is not None
                        assert runner.num_blocks_per_most_len_req is not None
                        self._dummy_precompute_and_update_kv_cache(
                            num_tokens=w,
                            num_reqs=runner.num_reqs_most_model_len,
                            num_blocks=runner.num_blocks_per_most_len_req,
                            sync=True,
                            pre_projected=True,
                        )

            if self._fuse_ctx_kv_enabled():
                fused_pairs = self._fused_ctx_draft_pairs()
                self._fused_pairs_set = set(fused_pairs)
                logger.info(
                    "DFlash/DSpark: TPU_DFLASH_FUSE_CTX_KV enabled; "
                    "precompiling %d fused (ctx, draft) pairs: %s",
                    len(fused_pairs),
                    fused_pairs,
                )
                for ctx_tokens, draft_tokens in fused_pairs:
                    self._dummy_fused_ctx_and_draft(
                        ctx_tokens=ctx_tokens,
                        draft_tokens=draft_tokens,
                        use_max_model_len=True,
                        sync=True,
                    )
                    if runner.most_model_len is not None:
                        self._dummy_fused_ctx_and_draft(
                            ctx_tokens=ctx_tokens,
                            draft_tokens=draft_tokens,
                            use_max_model_len=False,
                            sync=True,
                        )

    def _dummy_kv_update_inputs(
        self,
        num_tokens: int,
        num_reqs: int,
        num_blocks: int,
        pre_projected: bool = False,
    ) -> tuple[list[torch.Tensor] | torch.Tensor, AttentionMetadata]:
        """Cached `(aux hidden list or projected tensor, metadata)` for one
        KV-update shape; `(num_reqs, num_blocks)` is the target chunk's
        block-table geometry.
        """
        key = (num_tokens, num_reqs, num_blocks, pre_projected)
        entry = self._dummy_kv_input_cache.get(key)
        if entry is not None:
            return entry

        runner = self.runner
        # One [num_tokens, target_hidden] tensor per tagged target layer,
        # matching what the runner hands the real update (or one pre-projected
        # [num_tokens, draft_hidden] tensor when `pre_projected=True`).
        target_hidden = self.vllm_config.model_config.get_hidden_size()
        assert self.draft_model is not None
        # Use the model's compute dtype rather than embed_tokens.weight.dtype:
        # models like Ergo store FP32 embeddings while running aux states in BF16.
        dtype = (
            getattr(self.vllm_config.model_config, "dtype", None)
            or self.draft_model.model.embed_tokens.weight.dtype
        )
        if pre_projected:
            draft_cfg = getattr(self.speculative_config, "draft_model_config", None)
            draft_hidden = (
                draft_cfg.get_hidden_size()
                if draft_cfg is not None and hasattr(draft_cfg, "get_hidden_size")
                else target_hidden
            )
            dummy_hidden: list[torch.Tensor] | torch.Tensor = torch.zeros(
                (num_tokens, draft_hidden), dtype=dtype, device=runner.device
            )
        else:
            dummy_hidden = [
                torch.zeros(
                    (num_tokens, target_hidden), dtype=dtype, device=runner.device
                )
                for _ in self._target_layer_ids
            ]
        dummy_positions = torch.zeros(
            num_tokens, dtype=torch.int32, device=runner.device
        )

        block_tables = torch.zeros(
            (num_reqs * num_blocks,), dtype=torch.int32, device=runner.device
        )
        seq_lens = torch.zeros((num_reqs,), dtype=torch.int32, device=runner.device)
        seq_lens[0] = num_tokens

        query_start_loc = torch.zeros(
            (num_reqs + 1,), dtype=torch.int32, device=runner.device
        )
        query_start_loc[1:] = num_tokens

        # One request, row 0, holds every token: RPA requires each request
        # the distribution names to hold one.
        request_distribution = torch.tensor(
            [0, 0, 1], dtype=torch.int32, device=runner.device
        )

        dummy_attn_metadata = AttentionMetadata(
            input_positions=dummy_positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
        )
        entry = (dummy_hidden, dummy_attn_metadata)
        self._dummy_kv_input_cache[key] = entry
        return entry

    def _dummy_sp_project_and_gather_aux(
        self,
        num_tokens: int,
        tp_size: int,
        sync: bool,
    ) -> None:
        """Warm `_tpu_sp_project_and_gather_aux` for one SP target bucket."""
        runner = self.runner
        target_hidden = self.vllm_config.model_config.get_hidden_size()
        assert self.draft_model is not None
        dtype = (
            getattr(self.vllm_config.model_config, "dtype", None)
            or self.draft_model.model.embed_tokens.weight.dtype
        )
        shard_tokens = num_tokens // tp_size
        dummy_sp_hidden = tuple(
            torch.zeros((shard_tokens, target_hidden), dtype=dtype, device=runner.device)
            for _ in self._target_layer_ids
        )
        with set_vllm_model_wrapper_context(
            mesh=runner.mesh, vllm_config=self.vllm_config
        ):
            out = self._tpu_sp_project_and_gather_aux(dummy_sp_hidden)
            synchronize_tensors(out, wait=sync)

    def _dummy_precompute_and_update_kv_cache(
        self,
        num_tokens: int,
        num_reqs: int,
        num_blocks: int,
        sync: bool,
        pre_projected: bool = False,
    ) -> None:
        """One KV-update pass on constant dummies; `sync` waits on the host
        (precompile), otherwise the program is only enqueued (lockstep)."""
        runner = self.runner
        dummy_hidden, dummy_attn_metadata = self._dummy_kv_update_inputs(
            num_tokens, num_reqs, num_blocks, pre_projected=pre_projected
        )
        dummy_positions = cast(torch.Tensor, dummy_attn_metadata.input_positions)
        assert self.draft_model is not None

        with (
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=self.vllm_config
            ),
            self._draft_kv_write_sw1(),
        ):
            out = self._call_precompute_and_update_kv_cache(
                dummy_hidden,
                dummy_positions,
                tuple([dummy_attn_metadata] * len(self.draft_model.model.layers)),
                pre_projected=pre_projected,
            )
            if sync:
                # `_tpu_precompute_and_update_kv_cache` returns the unmodified
                # `hidden_states` tuple while mutating each draft layer's
                # `kv_cache` in place. Sync on the mutated caches so precompile
                # errors surface at the exact failing bucket rather than later.
                kv_caches: list[torch.Tensor] = []
                for layer in self.draft_model.model.layers:
                    kvc = getattr(layer.self_attn.attn, "kv_cache", None)
                    if isinstance(kvc, (list, tuple)):
                        kv_caches.extend(t for t in kvc if isinstance(t, torch.Tensor))
                    elif isinstance(kvc, torch.Tensor):
                        kv_caches.append(kvc)
                synchronize_tensors(kv_caches if kv_caches else out, wait=True)
            else:
                synchronize_tensors(out, wait=False)

    def _dummy_draft_forward(
        self,
        num_tokens: int,
        use_max_model_len: bool,
        sync: bool,
    ) -> None:
        """One draft forward on constant dummies; `sync` as in
        `_dummy_precompute_and_update_kv_cache`."""
        runner = self.runner
        block_size = self.block_size

        if num_tokens < block_size:
            raise ValueError(
                f"DFlash draft-forward bucket {num_tokens} is smaller than "
                f"its query block size {block_size}"
            )

        input_ids = torch.zeros((num_tokens), dtype=torch.int32).to(runner.device)
        positions = torch.zeros(num_tokens, dtype=torch.int32).to(runner.device)

        # Map actual request count based on block allocations; the guard
        # above makes this >= 1.
        actual_num_reqs = num_tokens // block_size

        num_tokens_per_req = num_tokens // actual_num_reqs
        query_lens = [num_tokens_per_req] * actual_num_reqs
        query_start_loc = torch.cumsum(
            torch.tensor([0] + query_lens, dtype=torch.int32), dim=0, dtype=torch.int32
        ).to(runner.device)

        seq_lens = (
            torch.ones((actual_num_reqs,), dtype=torch.int32).to(runner.device)
            * num_tokens_per_req
        )

        request_distribution = torch.tensor(
            self._draft_request_distribution(actual_num_reqs), dtype=torch.int32
        ).to(runner.device)

        per_layer_attn_metadata = self._build_attn_metadata_for_draft(
            num_reqs=actual_num_reqs,
            start_index=0,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=positions,
            padded_num_reqs=actual_num_reqs,
        )
        # Every row of a dummy draft forward is padding, as in the runner's
        # warmup steps.
        token_padding.mark_padding(0, num_tokens)

        with (
            # Same contract as propose(): precomputed DP metadata, no
            # hidden per-forward cross-DP all_reduce.
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.vllm_config
            ),
            self._draft_small_all_reduce_ctx(),
        ):
            draft_tokens_chunk, _ = self._dflash_forward_and_sample(
                input_ids, positions, block_size
            )
            synchronize_tensors(draft_tokens_chunk, wait=sync)

    def _dummy_fused_ctx_and_draft(
        self,
        ctx_tokens: int,
        draft_tokens: int,
        use_max_model_len: bool,
        sync: bool,
    ) -> None:
        """One fused context-KV update + draft forward on constant dummies."""
        runner = self.runner
        block_size = self.block_size
        if draft_tokens < block_size:
            raise ValueError(
                f"DFlash draft-forward bucket {draft_tokens} is smaller than "
                f"its query block size {block_size}"
            )
        if use_max_model_len:
            ctx_num_reqs = runner.num_reqs_max_model_len
            ctx_num_blocks = runner.max_num_blocks_per_req
        else:
            assert runner.num_reqs_most_model_len is not None
            assert runner.num_blocks_per_most_len_req is not None
            ctx_num_reqs = runner.num_reqs_most_model_len
            ctx_num_blocks = runner.num_blocks_per_most_len_req
        dummy_hidden, dummy_ctx_md = self._dummy_kv_update_inputs(
            ctx_tokens, ctx_num_reqs, ctx_num_blocks
        )
        dummy_ctx_positions = cast(torch.Tensor, dummy_ctx_md.input_positions)
        assert self.draft_model is not None
        ctx_md_tuple = tuple([dummy_ctx_md] * len(self.draft_model.model.layers))

        input_ids = torch.zeros((draft_tokens,), dtype=torch.int32).to(runner.device)
        positions = torch.zeros(draft_tokens, dtype=torch.int32).to(runner.device)
        actual_num_reqs = draft_tokens // block_size
        num_tokens_per_req = draft_tokens // actual_num_reqs
        query_lens = [num_tokens_per_req] * actual_num_reqs
        query_start_loc = torch.cumsum(
            torch.tensor([0] + query_lens, dtype=torch.int32), dim=0, dtype=torch.int32
        ).to(runner.device)
        seq_lens = (
            torch.ones((actual_num_reqs,), dtype=torch.int32).to(runner.device)
            * num_tokens_per_req
        )
        request_distribution = torch.tensor(
            self._draft_request_distribution(actual_num_reqs), dtype=torch.int32
        ).to(runner.device)
        per_layer_attn_metadata = self._build_attn_metadata_for_draft(
            num_reqs=actual_num_reqs,
            start_index=0,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=positions,
            padded_num_reqs=actual_num_reqs,
        )
        token_padding.mark_padding(0, draft_tokens)
        sw1_mask = self._prepare_sw1_layer_mask()
        with (
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=draft_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(draft_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.vllm_config
            ),
            self._draft_small_all_reduce_ctx(),
        ):
            draft_tokens_chunk, _ = self._call_fused_ctx_and_draft(
                dummy_hidden,
                dummy_ctx_positions,
                ctx_md_tuple,
                input_ids,
                positions,
                block_size,
                sw1_mask,
            )
            synchronize_tensors(draft_tokens_chunk, wait=sync)

    def profile_draft_ms(self, num_tokens: int) -> float:
        """Wall time in ms of one draft forward at this draft-forward bucket,
        the faster of two runs so a first run that compiles is not counted.

        Every collective-emitting rank must call this with the same buckets in
        the same order (the dummy forward pairs collectives like a warmup)."""
        timings = []
        for _ in range(2):
            started = time.perf_counter()
            self._dummy_draft_forward(num_tokens, use_max_model_len=True, sync=True)
            timings.append((time.perf_counter() - started) * 1e3)
        return min(timings)

    def _dp_draft_bucket(self, local_num_reqs: int = 0) -> int:
        """Draft-forward token bucket every lockstep rank runs this step."""
        num_reqs = dp_lockstep_num_reqs(self.runner._dp_step_max_reqs, local_num_reqs)
        return self._get_padded_len(num_reqs * self.block_size)

    @torch.no_grad()
    def _dp_dummy_kv_update(self) -> None:
        """One padding KV-update pass at the DP-coordinated target bucket.
        Runs on the decode path, so it must not wait on the host."""
        runner = self.runner
        bucket = runner._dp_target_bucket
        assert bucket is not None, "_dp_target_bucket unset in lockstep step"
        max_ctx = self._ctx_kv_max_tokens()
        if max_ctx > 0 and bucket > max_ctx:
            paddings = sorted(int(p) for p in runner.num_tokens_paddings)
            for lo in range(0, bucket, max_ctx):
                width = min(max_ctx, bucket - lo)
                sub_bucket = next((p for p in paddings if p >= width), width)
                self._dummy_precompute_and_update_kv_cache(
                    num_tokens=sub_bucket,
                    num_reqs=runner.num_reqs_max_model_len,
                    num_blocks=runner.max_num_blocks_per_req,
                    sync=False,
                )
            return
        self._dummy_precompute_and_update_kv_cache(
            num_tokens=bucket,
            num_reqs=runner.num_reqs_max_model_len,
            num_blocks=runner.max_num_blocks_per_req,
            sync=False,
        )

    @torch.no_grad()
    def _dp_dummy_forward(self) -> None:
        """One padding draft forward at the step's coordinated draft bucket."""
        self._dummy_draft_forward(
            num_tokens=self._dp_draft_bucket(), use_max_model_len=True, sync=False
        )

    def _dp_lockstep_sharded(self) -> bool:
        """True when the draft emits cross-DP collectives under EP-DP
        lockstep: it is TP-sharded, or it carries expert-parallel MoE
        layers. A replicated, MoE-free draft is entirely rank-local and
        takes no part in the lockstep pairing (as in Eagle3Proposer)."""
        if not self.runner._dp_lockstep_enabled():
            return False
        if not self._draft_replicated:
            return True
        # Model-static: resolve once, not on every decode step.
        if self._draft_has_moe_cache is None:
            if self.draft_model is None:
                return False
            self._draft_has_moe_cache = _draft_has_moe_layers(self.draft_model)
        return self._draft_has_moe_cache

    @torch.no_grad()
    def run_dp_dummy_context(self, num_chunks: int) -> None:
        """Pair context-only producer updates without proposing draft tokens."""
        if num_chunks <= 0 or self.draft_model is None:
            return
        if not self._dp_lockstep_sharded():
            return
        for _ in range(num_chunks):
            self._dp_dummy_kv_update()

    @torch.no_grad()
    def run_dp_dummy_draft(self, num_chunks: int) -> None:
        """Replay a busy rank's draft collectives on an idle/padding rank
        for `num_chunks` padding chunks (EP-DP lockstep)."""
        if num_chunks <= 0 or self.draft_model is None:
            return
        if not self._dp_lockstep_sharded():
            return
        # Collectives pair across ranks by emission order, and propose()
        # emits ALL KV-updates before ALL draft forwards, so the replay
        # keeps that phase structure -- never interleaved per chunk.
        self.run_dp_dummy_context(num_chunks)
        for _ in range(num_chunks):
            self._dp_dummy_forward()

    @staticmethod
    def _draft_small_all_reduce_ctx():
        """Opt-in ``TPU_DSPARK_SMALL_ALL_REDUCE=1`` (default off): allows
        ``small_all_reduce_op`` to fire on draft-model ``[T, H]`` BF16 TP
        all-reduces up to ``TPU_DSPARK_SMALL_ALL_REDUCE_MAX_ROWS`` (default
        128), while keeping larger buckets on XLA/SC-AR."""
        if os.environ.get("TPU_DSPARK_SMALL_ALL_REDUCE", "0").strip().lower() not in (
            "1",
            "true",
            "yes",
        ):
            return contextlib.nullcontext()
        from vllm_torchtpu.distributed import small_all_reduce_op

        raw = os.environ.get("TPU_DSPARK_SMALL_ALL_REDUCE_MAX_ROWS", "128").strip()
        try:
            cap = max(0, int(raw))
        except ValueError:
            cap = 128
        return small_all_reduce_op.allow_small_all_reduce(max_rows=cap)

    def _call_precompute_and_update_kv_cache(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
        pre_projected: bool = False,
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor:
        """Dispatch ctx-KV precompute (pre-projected SP path or standard)."""
        with self._draft_small_all_reduce_ctx():
            if pre_projected:
                assert isinstance(hidden_states, torch.Tensor)
                return self._tpu_precompute_and_update_kv_cache_projected(
                    hidden_states, positions, draft_md_tuple
                )
            return self._tpu_precompute_and_update_kv_cache(
                hidden_states, positions, draft_md_tuple
            )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_sp_project_and_gather_aux(
        self,
        hidden_states: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Project SP-sharded ``[T/TP, H]`` aux hidden states through ``fc`` +
        ``hidden_norm`` once per rank (``TP``x fewer FLOPs), then All-Gather
        the single projected ``[T/TP, H_draft] -> [T, H_draft]`` tensor."""
        return DFlashProposer._sp_project_and_gather_aux_impl(self, hidden_states)

    def _sp_project_and_gather_aux_impl(
        self,
        hidden_states: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        assert self.draft_model is not None
        self_model = self.draft_model.model
        if (
            getattr(self, "_use_fp8_fc", False)
            and self._fp8_fc_w_blocks is not None
        ):
            target_hidden = self._apply_fp8_fc_blocks(hidden_states)
        else:
            target_hidden = (
                hidden_states[0]
                if len(hidden_states) == 1
                else torch.cat(hidden_states, dim=-1)
            )
            if hasattr(self.draft_model, "combine_hidden_states"):
                target_hidden = self.draft_model.combine_hidden_states(target_hidden)
            elif (fc_layer := getattr(self_model, "fc", None)) is not None:
                target_hidden = fc_layer(target_hidden)
                if isinstance(target_hidden, tuple):
                    target_hidden = target_hidden[0]
        if hasattr(self_model, "hidden_norm"):
            target_hidden = self_model.hidden_norm(target_hidden)
        full_t = target_hidden.shape[0] * get_tensor_model_parallel_world_size()
        return dense_sequence_parallel.all_gather_tokens(
            target_hidden.contiguous(), full_t
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_precompute_and_update_kv_cache_projected(
        self,
        projected_hidden: torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
    ) -> torch.Tensor:
        """Compiled ctx-KV update for pre-projected ``[W, H_draft]`` hidden
        states (post-``fc`` + post-``hidden_norm`` from
        ``_tpu_sp_project_and_gather_aux``)."""
        out = DFlashProposer._precompute_and_update_kv_cache_impl(
            self,
            projected_hidden,
            positions,
            draft_md_tuple,
            pre_projected=True,
        )
        assert isinstance(out, torch.Tensor)
        return out

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_precompute_and_update_kv_cache(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor:
        """
        Projects target model hidden states directly into the draft model's KV space.

        Instead of computing KV projections and RoPE iteratively per layer (which would
        create L tiny, sequential XLA graphs), we project to a single massive flat
        tensor for all layers at once using `_fused_kv_weight`. We then reshape and
        compute RoPE across all layers simultaneously in a single vectorized operation.
        """
        return DFlashProposer._precompute_and_update_kv_cache_impl(
            self, hidden_states, positions, draft_md_tuple
        )

    def _precompute_and_update_kv_cache_impl(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
        sw1_layer_mask: tuple[bool, ...] | None = None,
        pre_projected: bool = False,
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor:
        """Unwrapped body shared by ``_tpu_precompute_and_update_kv_cache`` and
        ``_tpu_fused_ctx_and_draft``."""
        assert self.draft_model is not None
        self_model = self.draft_model.model
        use_block_fp8_fc = (
            not pre_projected
            and getattr(self, "_use_fp8_fc", False)
            and self._fp8_fc_w_blocks is not None
            and not callable(
                getattr(self.draft_model, "tpu_precompute_and_store_context_kv", None)
            )
            and not getattr(type(self.draft_model), "owns_context_kv", False)
        )
        if use_block_fp8_fc:
            # Fast zero-cat per-block FP8 `fc` path (kills 5x DUS + halves fc weight HBM).
            target_hidden = self._apply_fp8_fc_blocks(hidden_states)
            if hasattr(self_model, "hidden_norm"):
                target_hidden = self_model.hidden_norm(target_hidden)
        else:
            if isinstance(hidden_states, (list, tuple)):
                target_hidden = (
                    hidden_states[0]
                    if len(hidden_states) == 1
                    else torch.cat(hidden_states, dim=-1)
                )
            else:
                target_hidden = hidden_states

            if not pre_projected:
                # Only opt into TPU-specific hooks; upstream methods with a similar
                # name may call GPU custom ops. Other drafts use the TPU path below.
                tpu_precompute = getattr(
                    self.draft_model, "tpu_precompute_and_store_context_kv", None
                )
                if callable(tpu_precompute):
                    return tpu_precompute(target_hidden, positions, draft_md_tuple)
                if getattr(type(self.draft_model), "owns_context_kv", False):
                    return self.draft_model.precompute_and_store_context_kv(
                        target_hidden, positions, draft_md_tuple
                    )

                # Collapse the concatenated aux hidden states to the draft's width.
                # `combine_hidden_states` is the modern spelling; bare `fc` is what
                # drafters that predate it expose. The concatenated width is one
                # target hidden size per tagged layer.
                if hasattr(self.draft_model, "combine_hidden_states"):
                    target_hidden = self.draft_model.combine_hidden_states(
                        target_hidden
                    )
                elif (fc_layer := getattr(self_model, "fc", None)) is not None:
                    target_hidden = fc_layer(target_hidden)
                    if isinstance(target_hidden, tuple):
                        target_hidden = target_hidden[0]

                if hasattr(self_model, "hidden_norm"):
                    target_hidden = self_model.hidden_norm(target_hidden)

        # Project target_hidden to K and V dims for all draft layers
        # all_kv_flat shape: [num_ctx, L * 2 * nkv * hd]
        fused_kv_t = getattr(self, "_fused_kv_weight_t", None)
        if fused_kv_t is not None:
            if self_model._fused_kv_bias is None:
                all_kv_flat = torch.matmul(target_hidden, fused_kv_t)
            else:
                all_kv_flat = torch.addmm(
                    self_model._fused_kv_bias, target_hidden, fused_kv_t
                )
        else:
            all_kv_flat = F.linear(
                target_hidden, self_model._fused_kv_weight, self_model._fused_kv_bias
            )

        num_ctx = all_kv_flat.shape[0]
        L = len(self_model.layers)
        hd = self_model.layers[0].self_attn.head_dim
        nkv = self_model.layers[0].self_attn.num_kv_heads

        # Single contiguous copy that separates K/V and transposes to layer-major layout
        all_kv = (
            all_kv_flat.view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4).contiguous()
        )
        all_k = all_kv[0]  # [L, num_ctx, nkv, hd]
        all_v = all_kv[1]  # [L, num_ctx, nkv, hd]

        if hasattr(self_model.layers[0].self_attn, "k_norm"):
            kw = [layer.self_attn.k_norm.weight for layer in self_model.layers]
            kw_stack = torch.stack(kw, dim=0).view(L, 1, 1, hd).to(torch.float32)
            eps = self_model.layers[0].self_attn.k_norm.variance_epsilon
            # Compute RMSNorm variance, rsqrt, and weight multiply in FP32 to
            # match ir_ops.rms_norm (critical for tiny eps like Ergo's 1e-12).
            all_k_f32 = all_k.to(torch.float32)
            variance = all_k_f32.pow(2).mean(-1, keepdim=True)
            all_k_normed = (all_k_f32 * torch.rsqrt(variance + eps) * kw_stack).to(
                all_k.dtype
            )
        else:
            all_k_normed = all_k

        # Apply rotary_emb once across all layers on K only (rotating a zero
        # dummy Q is a no-op), then reuse a single [num_ctx, nq, hd] zeros
        # buffer across all layers.
        all_k_flat2 = all_k_normed.view(L * num_ctx, nkv, hd)
        positions_repeated = positions.repeat(L)
        roped_k_flat, _ = self_model.layers[0].self_attn.rotary_emb(
            positions_repeated, all_k_flat2, None
        )
        roped_k_all = roped_k_flat.view(L, num_ctx, nkv, hd)

        # Opt-in pure LBHNC SEQ_ALONG_LANE FP8 KV-write Pallas fast path
        # (replaces Lx sw=1 RPA launches + dummy_q + rpa_metadata_schedule).
        direct_kv_handle = getattr(self, "_direct_kv_write_handle", None)
        if direct_kv_handle is not None and direct_kv_handle.run(
            self.draft_model.model.layers,
            roped_k_all,
            all_v,
            draft_md_tuple,
        ):
            return hidden_states

        nq = self_model.layers[0].self_attn.num_heads
        dummy_q = torch.zeros(
            (num_ctx, nq, hd),
            device=target_hidden.device,
            dtype=target_hidden.dtype,
        )

        # 2. update kv cache in the compiled graph so XLA can fuse the mutations
        for i, layer in enumerate(self.draft_model.model.layers):
            attn_obj = layer.self_attn.attn
            kv_cache = attn_obj.kv_cache
            attn_impl = attn_obj.impl
            use_sw1 = sw1_layer_mask is not None and sw1_layer_mask[i]
            orig_sw = attn_impl.sliding_window if use_sw1 else None
            orig_decode_only = getattr(attn_impl, "decode_only", False)
            if use_sw1:
                attn_impl.sliding_window = 1
            if orig_decode_only:
                attn_impl.decode_only = False
            # Use normal forward pass to run RPA v3 and update KV cache
            attn_impl.forward(
                layer=attn_obj,
                query=dummy_q,
                key=roped_k_all[i],
                value=all_v[i],
                kv_cache=kv_cache,
                attn_metadata=draft_md_tuple[i],
            )
            if use_sw1:
                attn_impl.sliding_window = orig_sw
            if orig_decode_only:
                attn_impl.decode_only = orig_decode_only

        return hidden_states

    def _call_fused_ctx_and_draft(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        ctx_positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        sw1_layer_mask: tuple[bool, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch fused ctx-KV+draft."""
        return self._tpu_fused_ctx_and_draft(
            hidden_states,
            ctx_positions,
            draft_md_tuple,
            input_ids,
            positions,
            block_size,
            sw1_layer_mask,
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_fused_ctx_and_draft(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        ctx_positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        sw1_layer_mask: tuple[bool, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single XLA graph fusing context-KV precompute+write and draft
        forward+sample (opt-in via ``TPU_DFLASH_FUSE_CTX_KV=1``).

        Removes the separate context-KV module launch and its inter-module
        ``barrier-cores`` stall (~385 us on TPU v7x TP=32). Per-layer
        ``sliding_window=1`` kernels must be prebuilt via
        ``_prepare_sw1_layer_mask()`` before calling.
        """
        self._precompute_and_update_kv_cache_impl(
            hidden_states,
            ctx_positions,
            draft_md_tuple,
            sw1_layer_mask=sw1_layer_mask,
        )
        return self._forward_and_sample_impl(input_ids, positions, block_size)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compiled XLA graph for DFlash backbone forward pass and greedy sampling.

        Performs:
          1. Backbone model forward pass on input_ids and positions.
          2. Slices out the K mask tokens (skipping slot 0 base token).
          3. Computes draft logits and performs greedy argmax sampling in-graph.
        """
        return DFlashProposer._forward_and_sample_impl(
            self, input_ids, positions, block_size
        )

    def _forward_and_sample_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unwrapped body shared by ``_dflash_forward_and_sample`` and
        ``_tpu_fused_ctx_and_draft``."""
        # 1. Forward pass through draft model backbone
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        # 2. Slice off padding tokens added by static TPU bucketing
        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        # 3. Reshape and slice off slot 0 (base token), keeping only
        # the K mask token slots
        hidden_reshaped = valid_hidden.view(
            padded_num_reqs, block_size, hidden.shape[-1]
        )
        draft_hidden = hidden_reshaped[:, 1:, :].reshape(-1, hidden.shape[-1])

        # 4. Compute draft logits and run greedy argmax sampling inside the XLA graph
        logits = self.draft_model.compute_logits(draft_hidden)
        logits_3d = logits.view(padded_num_reqs, block_size - 1, logits.shape[-1])
        draft_tokens_chunk = logits_3d.argmax(dim=-1)

        return draft_tokens_chunk, hidden

    def _request_window_bounds(
        self,
        query_start_loc: torch.Tensor,
        position_ids: torch.Tensor,
        num_reqs: torch.Tensor,
        padded_num_reqs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per padded request row: the clamped request index, a
        `[padded_num_reqs, 1]` int32 live-row mask, and the positions of the
        request's first and last query token this step. Padding rows alias
        the last live request; callers zero them with the mask. Traced
        inline by both compiled input builders.

        `num_reqs` is a device scalar: the clamp and the mask are computed on
        device so the traced program does not depend on the live count."""
        req_indices = torch.arange(
            padded_num_reqs, dtype=torch.int32, device=query_start_loc.device
        )
        last_live = torch.clamp(num_reqs - 1, min=0)
        safe_req_indices = torch.minimum(req_indices, last_live)
        valid_mask = (req_indices < num_reqs).unsqueeze(1).to(torch.int32)
        start_positions = position_ids[query_start_loc[safe_req_indices]].unsqueeze(1)
        end_indices = torch.clamp(query_start_loc[safe_req_indices + 1] - 1, min=0)
        last_positions = position_ids[end_indices].unsqueeze(1)
        return safe_req_indices, valid_mask, start_positions, last_positions

    def _layout_draft_block(
        self,
        base_tokens: torch.Tensor,
        base_pos: torch.Tensor,
        block_size: int,
        padded_len: int,
        mask_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lay out `[base, MASK x K]` per request from `base_tokens`
        (`[padded_num_reqs]`) and `base_pos` (`[padded_num_reqs, 1]`).

        Returns `(input_ids, positions, seq_lens)` at the static shapes the
        draft forward compiles against. Traced inline by both compiled
        input builders, so the layout, padding and clamps exist once.
        """
        device = base_tokens.device
        padded_num_reqs = base_tokens.shape[0]

        # Format input_ids with base tokens and MASK placeholders
        input_ids = torch.full(
            (padded_len,), mask_token_id, dtype=torch.int32, device=device
        )
        scatter_indices = torch.arange(
            0,
            padded_num_reqs * block_size,
            block_size,
            dtype=torch.int32,
            device=device,
        )
        input_ids.scatter_(0, scatter_indices, base_tokens)

        offsets = torch.arange(
            0, block_size, dtype=torch.int32, device=device
        ).unsqueeze(0)
        positions_unpadded = (base_pos + offsets).flatten()
        positions = F.pad(
            positions_unpadded, (0, padded_len - positions_unpadded.shape[0]), value=0
        )
        # Clamp to max_model_len to prevent out-of-bounds RoPE and kernel indexing.
        positions = torch.clamp(positions, max=self._max_model_len - 1)
        seq_lens = torch.clamp(
            base_pos.squeeze(1) + block_size, max=self._max_model_len
        )
        return input_ids, positions, seq_lens

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_build_dflash_inputs_next_tokens(
        self,
        next_tokens_device: torch.Tensor,
        query_start_loc: torch.Tensor,
        position_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        num_reqs: torch.Tensor,
        block_size: int,
        padded_len: int,
        mask_token_id: int,
        invalid_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compiled XLA graph that builds the drafter's inputs directly from the target
        model's output.

        Args:
            next_tokens_device: Tensor of shape [rows, K+1] containing the target
                model's accepted tokens for this step, `rows` the chunk's bucketed
                request count. Padded with `invalid_token_id`.
            query_start_loc: 1D Tensor containing starting query locations per request.
            position_ids: 1D Tensor containing position IDs.
            draft_lengths: Number of verified drafts per request (0 for prompt chunks).
            num_reqs: Number of active requests, as a device scalar (int32).
            block_size: K + 1 (1 base token + K draft mask slots).
            padded_len: Total length of the flattened tensors
                (padded_num_reqs * block_size).
            mask_token_id: The vocabulary ID for the MASK token.
            invalid_token_id: The ID denoting unused/padding tokens
                in next_tokens_device.

        Returns:
            input_ids: 1D Tensor of shape [padded_len] formatted as:
                [Base, MASK, MASK, ..., Base, MASK, MASK, ...]
            positions: 1D Tensor of shape [padded_len] containing the
                absolute positional encodings:
                [Pos, Pos+1, Pos+2, ..., Pos', Pos'+1, Pos'+2, ...]
            seq_lens: 1D Tensor of shape [padded_num_reqs] containing the
                new sequence lengths.
        """
        padded_num_reqs = padded_len // block_size

        # Both are static buckets; the live count enters only via `num_reqs`.
        next_tokens_device_padded = fit_rows(
            next_tokens_device, padded_num_reqs, invalid_token_id
        ).to(torch.int32)

        (safe_req_indices, valid_mask, start_positions, last_positions) = (
            self._request_window_bounds(
                query_start_loc, position_ids, num_reqs, padded_num_reqs
            )
        )
        start_positions_padded = (start_positions * valid_mask).to(torch.int32)

        # Count accepted tokens per request and extract the base token
        num_valid = (next_tokens_device_padded != invalid_token_id).sum(
            dim=1, dtype=torch.int32
        )
        last_valid_col = torch.clamp(num_valid, min=1) - 1
        base_tokens = next_tokens_device_padded.gather(
            1, last_valid_col.unsqueeze(1)
        ).squeeze(1)
        # Replace invalid_token_id (-1) with mask_token_id for padding rows.
        base_tokens = torch.where(
            base_tokens == invalid_token_id,
            torch.full_like(base_tokens, mask_token_id),
            base_tokens,
        )
        num_accepted = num_valid.unsqueeze(1).to(torch.int32)

        # Anchor verify windows at start + num_accepted;
        # anchor prompt chunks at last_pos + 1.
        num_draft = draft_lengths[safe_req_indices].unsqueeze(1)
        is_verify_window = (num_draft > 0).to(torch.int32)
        verify_base = start_positions_padded + num_accepted
        prompt_base = ((last_positions + 1) * valid_mask).to(torch.int32)
        base_pos = is_verify_window * verify_base + (1 - is_verify_window) * prompt_base

        return self._layout_draft_block(
            base_tokens, base_pos, block_size, padded_len, mask_token_id
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_build_dflash_inputs_seed(
        self,
        device_seed: torch.Tensor,
        query_start_loc: torch.Tensor,
        position_ids: torch.Tensor,
        num_reqs: torch.Tensor,
        block_size: int,
        padded_len: int,
        mask_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compiled XLA graph that builds the drafter's inputs from a
        1D tensor of seed tokens.

        Args:
            device_seed: 1D Tensor of shape [rows] containing base tokens,
                `rows` the chunk's bucketed request count.
            query_start_loc: 1D Tensor containing starting query locations per request.
            position_ids: 1D Tensor containing position IDs.
            num_reqs: Number of active requests, as a device scalar (int32).
            block_size: K + 1 (1 base token + K draft mask slots).
            padded_len: Total length of the flattened tensors
                (padded_num_reqs * block_size).
            mask_token_id: The vocabulary ID for the MASK token.

        Returns:
            input_ids: 1D Tensor of shape [padded_len] formatted as:
                [SeedToken, MASK, MASK, ..., SeedToken2, MASK, MASK, ...]
            positions: 1D Tensor of shape [padded_len] containing the
                absolute positional encodings:
                [Pos, Pos+1, Pos+2, ..., Pos', Pos'+1, Pos'+2, ...]
            seq_lens: 1D Tensor of shape [padded_num_reqs] containing the
                new sequence lengths.
        """
        padded_num_reqs = padded_len // block_size

        # Fit the bucketed seed rows to the draft rows (static buckets).
        base_tokens = fit_rows(device_seed, padded_num_reqs, 0).to(torch.int32)

        # Anchor one past the last prompt token in the chunk.
        _, valid_mask, _, last_positions = self._request_window_bounds(
            query_start_loc, position_ids, num_reqs, padded_num_reqs
        )
        base_pos = ((last_positions + 1) * valid_mask).to(torch.int32)

        return self._layout_draft_block(
            base_tokens, base_pos, block_size, padded_len, mask_token_id
        )
