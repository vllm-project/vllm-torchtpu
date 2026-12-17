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
import time
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model_loader

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackendImpl,
)
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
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
        self._use_sharded_fc = False
        self._use_sharded_fc_arg = bool(envs.TPU_DFLASH_SHARDED_FC_ARG)
        self._fc_tp_size = 1
        self._fc_col_chunk = 0
        self._fc_col_start = 0
        self._fc_col_end = 0
        self._fc_rank_t: torch.Tensor | None = None
        self._local_fc_weight: torch.Tensor | None = None
        self._fused_kv_weight_t: torch.Tensor | None = None
        self._sw1_prepared_impls: set[int] = set()
        self._fused_pairs_set: set[tuple[int, int]] | None = None
        self._use_batched_rpa_decode_for_draft = False

    @property
    def block_size(self) -> int:
        """Tokens per request in a draft forward (see _query_block_size)."""
        return self._query_block_size(self.speculative_config.num_speculative_tokens)

    def _draft_request_distribution(
        self, padded_num_reqs: int, *, device: torch.device
    ) -> torch.Tensor:
        """Build draft request_distribution, routing causal batched_rpa to RPAd."""
        decode_end = padded_num_reqs if self._use_batched_rpa_decode_for_draft else 0
        return torch.tensor(
            [decode_end, decode_end, padded_num_reqs],
            dtype=torch.int32,
            device=device,
        )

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
            rd = self._draft_request_distribution(
                padded_num_reqs, device=self.runner.device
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
        # Tag the target model to extract aux hidden states
        target_layers = [idx + 1 for idx in self._target_layer_ids]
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

        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config, AttentionLayerBase
        )
        self._draft_attn_layer_names = (
            set(all_attn_layers.keys()) - target_attn_layer_names
        )
        for name in self._draft_attn_layer_names:
            all_attn_layers[name].is_draft_layer = True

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
        draft_dtype: Any = getattr(self.vllm_config.model_config, "dtype", None)
        embed_tokens: Any = getattr(self.draft_model.model, "embed_tokens", None)
        embed_weight: Any = getattr(embed_tokens, "weight", None)
        if (
            isinstance(draft_dtype, torch.dtype)
            and isinstance(embed_weight, torch.Tensor)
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

        batched_rpa_decode_ok = bool(self.draft_model.model.layers)
        with set_vllm_model_wrapper_context(
            mesh=self.runner.mesh, vllm_config=self.vllm_config
        ):
            for i, layer in enumerate(self.draft_model.model.layers):
                sub_attn = getattr(layer, "self_attn", None)
                attn_obj = (
                    getattr(sub_attn, "attn", None) if sub_attn is not None else None
                )
                if attn_obj is None:
                    batched_rpa_decode_ok = False
                    continue
                attn_impl = attn_obj.impl
                if isinstance(attn_impl, PallasAttentionBackendImpl):
                    attn_impl.layer_idx = i
                    attn_impl.use_causal_mask = layer_causal_list[i]
                    if (
                        self.speculative_config.method == "dspark"
                        and attn_impl.kv_cache_quantized_dtype is not None
                        and getattr(attn_obj, "_v_scale_float", 1.0) == 1.0
                    ):
                        logger.warning_once(
                            "DSpark draft attention layer %d is using %s KV "
                            "cache with uncalibrated v_scale=1.0; models "
                            "without v_norm (e.g. Ergo-dspark) can overflow FP8 "
                            "clamping and collapse acceptance. Prefer setting "
                            '"kv_cache_dtype": "bfloat16" in '
                            "--speculative-config or "
                            "--kv-cache-dtype-skip-layers sliding_window.",
                            i,
                            attn_impl.kv_cache_quantized_dtype,
                        )
                    attn_impl.initialize_kernel(attn_obj)
                    if not (
                        isinstance(attn_impl, PallasBatchedRPAAttentionBackendImpl)
                        and attn_impl.use_causal_mask
                        and attn_impl.decode_query_size >= self.block_size
                    ):
                        batched_rpa_decode_ok = False
                else:
                    batched_rpa_decode_ok = False

        self._use_batched_rpa_decode_for_draft = (
            envs.VLLM_TPU_ERGO_BATCHED_RPA_TUNED and batched_rpa_decode_ok
        )
        self._static_attn_tensors_cache.clear()
        self._sw1_prepared_impls.clear()
        self._fused_pairs_set = None
        self._init_sharded_fc()
        self._init_fused_kv_weight_t()

    def _init_sharded_fc(self) -> None:
        """Shard a replicated unquantized ``fc`` projector row-parallel across TP.

        Reads ``envs.TPU_DFLASH_SHARDED_FC`` (default True) and stores weights in
        canonical ``(k, n)`` layout with a rank-invariant device index tensor
        ``_fc_rank_t`` so every TP rank compiles the identical HLO before the
        ``tensor_model_parallel_all_reduce``.
        """
        self._use_sharded_fc = False
        self._use_sharded_fc_arg = bool(envs.TPU_DFLASH_SHARDED_FC_ARG)
        self._fc_tp_size = 1
        self._fc_col_chunk = 0
        self._fc_col_start = 0
        self._fc_col_end = 0
        self._fc_rank_t = None
        self._local_fc_weight = None
        self._use_sharded_fc_fp8 = False
        self._local_fc_weight_fp8 = None
        self._local_fc_weight_scale = None
        if not envs.TPU_DFLASH_SHARDED_FC:
            return
        if self._draft_replicated or self.draft_model is None:
            return
        self_model = getattr(self.draft_model, "model", None)
        if self_model is None or not getattr(self_model, "use_aux_hidden_state", True):
            return
        fc = getattr(self_model, "fc", None)
        if (
            fc is None
            or getattr(fc, "tp_size", 1) != 1
            or getattr(fc, "bias", None) is not None
        ):
            return
        qm = getattr(fc, "quant_method", None)
        if qm is not None and type(qm).__name__ not in (
            "UnquantizedLinearMethod",
            "VllmUnquantizedLinearMethod",
        ):
            return
        raw_weight = getattr(fc, "weight", None)
        if not isinstance(raw_weight, torch.Tensor):
            return
        weight = cast(torch.Tensor, raw_weight)
        if weight.ndim != 2 or not weight.is_floating_point():
            return
        try:
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
        except Exception:
            return
        flipped = bool(getattr(fc, WEIGHT_FLIPPED_ATTR, False))
        in_dim = weight.shape[0] if flipped else weight.shape[1]
        if tp_size <= 1 or in_dim % tp_size != 0:
            return
        col_chunk = in_dim // tp_size
        col_start = tp_rank * col_chunk
        col_end = col_start + col_chunk
        self._use_sharded_fc = True
        self._fc_tp_size = tp_size
        self._fc_col_chunk = col_chunk
        self._fc_col_start = col_start
        self._fc_col_end = col_end
        self._fc_rank_t = torch.tensor(
            [tp_rank], dtype=torch.int64, device=weight.device
        )
        local_fc = (
            weight[col_start:col_end, :].contiguous()
            if flipped
            else weight[:, col_start:col_end].transpose(0, 1).contiguous()
        )
        self._local_fc_weight = local_fc
        if (
            envs.TPU_DFLASH_FC_FP8
            and local_fc.dtype == torch.bfloat16
            and local_fc.device.type == "tpu"
            and local_fc.shape[0] % 128 == 0
            and local_fc.shape[1] % 128 == 0
        ):
            fp8_linear_op.register_fp8_linear_ops()
            with torch.no_grad():
                w_f32 = local_fc.detach().to(torch.float32)
                amax = w_f32.abs().amax(dim=0)
                w_scale = torch.where(
                    amax > 0.0, amax * (1.0 / 448.0), torch.ones_like(amax)
                )
                w_inv = torch.where(amax > 0.0, 448.0 / amax, torch.zeros_like(amax))
                w_q = torch.clamp(w_f32 * w_inv.unsqueeze(0), -448.0, 448.0).to(
                    torch.float8_e4m3fn
                )
                self._local_fc_weight_fp8 = w_q.contiguous()
                self._local_fc_weight_scale = w_scale.contiguous()
                self._use_sharded_fc_fp8 = True
        logger.info(
            "DFlash/DSpark: enabled row-parallel sharded fc "
            "(tp=%d, cols=[%d, %d)/%d, canonical_kn=%s, fp8=%s, %.1f MB/rank).",
            tp_size,
            col_start,
            col_end,
            in_dim,
            list(local_fc.shape),
            self._use_sharded_fc_fp8,
            local_fc.numel() * local_fc.element_size() / 1e6,
        )

    def _init_fused_kv_weight_t(self) -> None:
        """Cache canonical ``(k, n)`` ``_fused_kv_weight_t`` once at load.

        If ``VllmUnquantizedLinearMethod`` flipped each draft layer's
        ``qkv_proj.weight`` to ``[hidden, q_size + 2 * kv_size]``
        (``WEIGHT_FLIPPED_ATTR``), repair ``_fused_kv_weight`` from dim 1.
        """
        self._fused_kv_weight_t = None
        if self.draft_model is None:
            return
        self_model = getattr(self.draft_model, "model", None)
        if self_model is None:
            return

        use_tpu_linear = envs.TPU_DFLASH_TPU_LINEAR
        layers = getattr(self_model, "layers", None) or []
        flipped_kv_slices: list[torch.Tensor] = []
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            qkv_proj = getattr(attn, "qkv_proj", None)
            q_size = getattr(attn, "q_size", None)
            raw_w = getattr(qkv_proj, "weight", None)
            if (
                not isinstance(q_size, int)
                or not getattr(qkv_proj, WEIGHT_FLIPPED_ATTR, False)
                or not isinstance(raw_w, torch.Tensor)
            ):
                flipped_kv_slices.clear()
                break
            w = cast(torch.Tensor, raw_w)
            if w.ndim != 2 or w.dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                flipped_kv_slices.clear()
                break
            flipped_kv_slices.append(w[:, q_size:])
        if flipped_kv_slices:
            kv_t = torch.cat(flipped_kv_slices, dim=1).contiguous()
            self_model._fused_kv_weight = kv_t.transpose(0, 1).contiguous()
            if use_tpu_linear:
                self._fused_kv_weight_t = kv_t
                logger.info(
                    "DFlash/DSpark: rebuilt _fused_kv_weight from WEIGHT_FLIPPED "
                    "qkv_proj and cached canonical (k, n) %s.",
                    list(kv_t.shape),
                )
            return

        raw_fused_w = getattr(self_model, "_fused_kv_weight", None)
        if use_tpu_linear and isinstance(raw_fused_w, torch.Tensor):
            fused_w = cast(torch.Tensor, raw_fused_w)
            if fused_w.ndim == 2 and fused_w.is_floating_point():
                fused_t = fused_w.transpose(0, 1).contiguous()
                self._fused_kv_weight_t = fused_t
                logger.info(
                    "DFlash/DSpark: cached pre-transposed _fused_kv_weight_t %s.",
                    list(fused_t.shape),
                )

    def _load_draft_model(self) -> None:
        logger.info("Loading DFlash draft model...")
        model_loader = get_model_loader(self.vllm_config.load_config)
        draft_tp1_ctx = (
            _force_draft_tp1() if self._draft_replicated else contextlib.nullcontext()
        )
        draft_vllm_config = copy.copy(self.vllm_config)
        if getattr(self.speculative_config, "kv_cache_dtype", None) is not None:
            draft_vllm_config.cache_config = copy.copy(self.vllm_config.cache_config)
            draft_vllm_config.cache_config.cache_dtype = (
                self.speculative_config.kv_cache_dtype
            )
        if self._draft_replicated and not self._draft_tp_matches_target:
            disable_ep_weight_filter_for_replicated_draft(draft_vllm_config)
        draft_model_config = copy.copy(self.speculative_config.draft_model_config)
        draft_model_config.runner_type = "draft"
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
        """Opt-in ``TPU_DFLASH_DRAFT_TOKEN_PADDINGS`` (default empty / off).

        Decouples draft-forward padding buckets from target
        ``num_tokens_paddings``. Accepts ``"auto"`` or a comma-separated list of
        positive multiples of ``block_size``.
        """
        raw = envs.TPU_DFLASH_DRAFT_TOKEN_PADDINGS.strip().lower()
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
        non-block verify buckets never trigger invalid partial-block forwards.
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

    @contextlib.contextmanager
    def _draft_kv_write_sw1(self):
        """Temporarily narrow each draft layer's RPA ``sliding_window`` to 1
        during context-KV writes so RPA skips past KV pages while still
        writing every new K/V token bit-identically (``TPU_DFLASH_KV_WRITE_SW1``).
        """
        if not envs.TPU_DFLASH_KV_WRITE_SW1:
            yield
            return
        draft_model = self.draft_model
        layers = getattr(getattr(draft_model, "model", None), "layers", None)
        if not layers:
            yield
            return
        saved: list[tuple[Any, int | None]] = []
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
                    attn_impl.sliding_window = orig_sw
                    continue
                saved.append((attn_impl, orig_sw))
        try:
            yield
        finally:
            for attn_impl, orig_sw in saved:
                attn_impl.sliding_window = orig_sw

    def _prebuild_sw1_kernel(self, attn_impl, attn_obj) -> bool:
        """Eagerly build and cache the ``sliding_window=1`` RPA kernel variant
        outside ``torch.compile`` so Pallas custom-op construction stays traced.
        """
        if id(attn_impl) in self._sw1_prepared_impls:
            return True
        build = getattr(attn_impl, "_build_rpa_kernel", None)
        if build is None:
            self._sw1_prepared_impls.add(id(attn_impl))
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
        except Exception as e:
            logger.warning(
                "DFlash/DSpark: could not prebuild sliding_window=1 RPA kernel "
                "(%s: %s); context-KV writes keep the full draft window.",
                type(e).__name__,
                e,
            )
            return False
        self._sw1_prepared_impls.add(id(attn_impl))
        return True

    def _prepare_sw1_layer_mask(self) -> tuple[bool, ...]:
        """Prebuild ``sliding_window=1`` RPA kernels outside ``torch.compile``
        and return a static per-layer bool tuple for the fused ctx+draft graph.
        """
        layers = getattr(getattr(self.draft_model, "model", None), "layers", None)
        if not layers:
            return ()
        if not envs.TPU_DFLASH_KV_WRITE_SW1:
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

        Opt-in via ``envs.TPU_DFLASH_FUSE_CTX_KV``; disabled under EP-DP lockstep
        to preserve phase-ordered collective pairing with idle DP ranks, and
        disabled for custom-precompute draft models.
        """
        if not envs.TPU_DFLASH_FUSE_CTX_KV:
            return False
        if self.draft_model is None:
            return False
        if self._dp_lockstep_sharded():
            return False
        return not (
            callable(
                getattr(self.draft_model, "tpu_precompute_and_store_context_kv", None)
            )
            or getattr(type(self.draft_model), "owns_context_kv", False)
        )

    def _fused_ctx_draft_pairs(self) -> list[tuple[int, int]]:
        """Bounded ``(ctx_tokens, draft_tokens)`` pairs for the fused graph."""
        max_ctx = envs.TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS
        ctx_cap = self._ctx_kv_max_tokens()
        if ctx_cap > 0:
            max_ctx = min(max_ctx, ctx_cap) if max_ctx > 0 else ctx_cap
        target_buckets = sorted(self.runner.num_tokens_paddings)
        draft_buckets = sorted(self.draft_forward_buckets())
        target_set = set(target_buckets)
        verify_len = int(self.speculative_config.num_speculative_tokens) + 1
        av_enabled = bool(
            getattr(self.speculative_config, "enable_adaptive_verification", False)
        )
        include_trimmed = av_enabled or envs.TPU_DFLASH_FUSE_CTX_KV_TRIMMED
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
        compacts out requests with 0 tokens in ``[lo, hi)``.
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
        # Tokens belonging to request r that fall strictly after `hi`.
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
        zero_s = torch.zeros((), dtype=torch.int32, device=dev)
        rd_comp = torch.stack([zero_s, zero_s, n_active]).to(torch.int32)

        return AttentionMetadata(
            input_positions=sub_positions,
            block_tables=bt_comp,
            seq_lens=kv_comp,
            query_start_loc=cu_comp,
            request_distribution=rd_comp,
        )

    def _ctx_kv_max_tokens(self) -> int:
        """Maximum token width per draft ctx-KV update call (default 0 / off).

        When ``TPU_DFLASH_CTX_KV_MAX_TOKENS > 0``, target prefill steps with
        ``num_tokens > max_ctx`` split into ``<= max_ctx``-token sub-chunks with
        exact metadata slicing.
        """
        val = envs.TPU_DFLASH_CTX_KV_MAX_TOKENS
        if val == 0:
            return 0
        paddings = getattr(self.runner, "num_tokens_paddings", None)
        if paddings:
            eligible = [int(p) for p in paddings if int(p) <= val]
            if eligible:
                return max(eligible)
        return val

    def _run_chunked_ctx_kv_update(
        self,
        target_hidden: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
    ) -> None:
        """Run ctx-KV precompute in ``<= _ctx_kv_max_tokens`` exact sub-chunks."""
        aux0 = (
            target_hidden[0]
            if isinstance(target_hidden, (list, tuple))
            else target_hidden
        )
        num_tokens = int(aux0.shape[0])
        max_ctx = self._ctx_kv_max_tokens()
        if max_ctx <= 0 or num_tokens <= max_ctx:
            self._call_precompute_and_update_kv_cache(
                target_hidden, positions, draft_md_tuple
            )
            return

        paddings = sorted(
            int(p) for p in getattr(self.runner, "num_tokens_paddings", [max_ctx])
        )
        for lo in range(0, num_tokens, max_ctx):
            hi = min(lo + max_ctx, num_tokens)
            width = hi - lo
            padded_w = next((p for p in paddings if p >= width), width)
            if isinstance(target_hidden, (list, tuple)):
                sub_hidden: (
                    tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor
                ) = [
                    F.pad(h[lo:hi], (0, 0, 0, padded_w - width))
                    if padded_w > width
                    else h[lo:hi]
                    for h in target_hidden
                ]
            else:
                sub_hidden = (
                    F.pad(target_hidden[lo:hi], (0, 0, 0, padded_w - width))
                    if padded_w > width
                    else target_hidden[lo:hi]
                )
            sub_pos = (
                F.pad(positions[lo:hi], (0, padded_w - width))
                if padded_w > width
                else positions[lo:hi]
            )
            md_cache: dict[int, AttentionMetadata] = {}
            sub_mds: list[AttentionMetadata] = []
            for md in draft_md_tuple:
                mid = id(md)
                if mid not in md_cache:
                    md_cache[mid] = self._slice_ctx_kv_metadata(md, lo, hi, sub_pos)
                sub_mds.append(md_cache[mid])
            self._call_precompute_and_update_kv_cache(
                sub_hidden, sub_pos, tuple(sub_mds)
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
        aux_hidden = target_hidden[0]
        num_tokens = aux_hidden.shape[0]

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
            self._run_chunked_ctx_kv_update(target_hidden, positions, draft_md_tuple)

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

        # Single-chunk fused decode fast path (TPU_DFLASH_FUSE_CTX_KV=1):
        # combine context-KV precompute+write and draft forward+sample into one
        # compiled XLA graph so TPU skips the inter-module barrier stall.
        if len(chunks) == 1 and self._fuse_ctx_kv_enabled():
            chunk = chunks[0]
            self._require_aux_hidden_states(chunk)
            target_hidden = chunk.aux_hidden_states
            num_ctx = target_hidden[0].shape[0]
            next_tokens_device = (
                next_tokens_per_chunk[0] if next_tokens_per_chunk else None
            )
            chunk_seed = device_seed[0] if device_seed is not None else None
            input_ids, positions, seq_lens = self._prepare_dflash_inputs(
                chunk, next_tokens_device=next_tokens_device, device_seed=chunk_seed
            )
            padded_len = input_ids.shape[0]
            if self._fused_pairs_set is None:
                self._fused_pairs_set = set(self._fused_ctx_draft_pairs())
            use_fused = (num_ctx, padded_len) in self._fused_pairs_set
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
                ):
                    draft_tokens_chunk, draft_aux = self._tpu_fused_ctx_and_draft(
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
                ):
                    draft_tokens_chunk, draft_aux = self._dflash_forward_and_sample(
                        input_ids, positions, block_size
                    )
            draft_logits_per_chunk = [draft_tokens_chunk]
            self._observe_draft_aux(draft_aux, 0, chunk)
        else:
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
                        num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                            padded_len
                        ),
                    ),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.vllm_config
                    ),
                ):
                    draft_tokens_chunk, draft_aux = self._dflash_forward_and_sample(
                        input_ids, positions, block_size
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

        with runner._precompile_timed("drafter first pass"):
            precompile_buckets = sorted(
                set(self._draft_token_paddings()) | draft_buckets
            )
            for num_tokens in precompile_buckets:
                # Precompile KV Cache Update Graph (used in both prefill and
                # decode). It runs at the target's bucket, capped at `max_ctx`
                # because larger buckets split into `<= max_ctx` sub-chunks.
                if num_tokens in target_buckets and (
                    max_ctx <= 0 or num_tokens <= max_ctx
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
                # draft forward needs a full block.
                if num_tokens not in draft_buckets:
                    continue

                self._dummy_draft_forward(
                    num_tokens=num_tokens, use_max_model_len=True, sync=True
                )
                if runner.most_model_len is not None:
                    self._dummy_draft_forward(
                        num_tokens=num_tokens, use_max_model_len=False, sync=True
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
    ) -> tuple[list[torch.Tensor], AttentionMetadata]:
        """Cached `(aux hidden list, metadata)` for one KV-update shape;
        `(num_reqs, num_blocks)` is the target chunk's block-table geometry.
        """
        key = (num_tokens, num_reqs, num_blocks)
        entry = self._dummy_kv_input_cache.get(key)
        if entry is not None:
            return entry

        runner = self.runner
        # One [num_tokens, target_hidden] tensor per tagged target layer,
        # matching what the runner hands the real update.
        target_hidden = self.vllm_config.model_config.get_hidden_size()
        assert self.draft_model is not None
        target_model = getattr(runner, "model", None)
        aux_dtype = getattr(target_model, "aux_hidden_state_dtype", None)
        dtype = (
            aux_dtype
            if isinstance(aux_dtype, torch.dtype)
            else self.draft_model.model.embed_tokens.weight.dtype
        )
        dummy_hidden = [
            torch.zeros((num_tokens, target_hidden), dtype=dtype, device=runner.device)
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

    def _dummy_precompute_and_update_kv_cache(
        self,
        num_tokens: int,
        num_reqs: int,
        num_blocks: int,
        sync: bool,
    ) -> None:
        """One KV-update pass on constant dummies; `sync` waits on the host
        (precompile), otherwise the program is only enqueued (lockstep)."""
        runner = self.runner
        dummy_hidden, dummy_attn_metadata = self._dummy_kv_update_inputs(
            num_tokens, num_reqs, num_blocks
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
            )
            synchronize_tensors(out, wait=sync)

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

        request_distribution = self._draft_request_distribution(
            actual_num_reqs, device=runner.device
        )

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
        request_distribution = self._draft_request_distribution(
            actual_num_reqs, device=runner.device
        )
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
        ):
            draft_tokens_chunk, _ = self._tpu_fused_ctx_and_draft(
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

    def _call_precompute_and_update_kv_cache(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor:
        """Dispatch ctx-KV precompute, passing ``fc_rank_t`` as an explicit
        compiled graph input when ``TPU_DFLASH_SHARDED_FC_ARG=1``."""
        if (
            getattr(self, "_use_sharded_fc", False)
            and getattr(self, "_use_sharded_fc_arg", False)
            and getattr(self, "_fc_rank_t", None) is not None
        ):
            assert self._fc_rank_t is not None
            return self._tpu_precompute_and_update_kv_cache_with_rank(
                hidden_states, positions, draft_md_tuple, self._fc_rank_t
            )
        return self._tpu_precompute_and_update_kv_cache(
            hidden_states, positions, draft_md_tuple
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_precompute_and_update_kv_cache_with_rank(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
        fc_rank_t: torch.Tensor,
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor:
        """Rank-invariant compiled ctx-KV precompute with ``fc_rank_t`` as a
        runtime graph input (never a lifted ``get_attr`` constant)."""
        return DFlashProposer._precompute_and_update_kv_cache_impl(
            self, hidden_states, positions, draft_md_tuple, fc_rank_t=fc_rank_t
        )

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
        fc_rank_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor:
        """Unwrapped body shared by ``_tpu_precompute_and_update_kv_cache`` and
        ``_tpu_fused_ctx_and_draft``."""
        assert self.draft_model is not None
        self_model = self.draft_model.model
        if isinstance(hidden_states, (list, tuple)):
            target_hidden = (
                hidden_states[0]
                if len(hidden_states) == 1
                else torch.cat(hidden_states, dim=-1)
            )
        else:
            target_hidden = hidden_states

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
        if getattr(self, "_use_sharded_fc", False):
            assert self._local_fc_weight is not None
            rank_t = (
                fc_rank_t
                if fc_rank_t is not None
                else getattr(self, "_fc_rank_t", None)
            )
            if rank_t is not None:
                local_in = (
                    target_hidden.view(
                        target_hidden.shape[0],
                        self._fc_tp_size,
                        self._fc_col_chunk,
                    )
                    .index_select(1, rank_t)
                    .squeeze(1)
                    .to(self._local_fc_weight.dtype)
                )
            else:
                local_in = target_hidden[:, self._fc_col_start : self._fc_col_end].to(
                    self._local_fc_weight.dtype
                )
            if (
                getattr(self, "_use_sharded_fc_fp8", False)
                and self._local_fc_weight_fp8 is not None
                and self._local_fc_weight_scale is not None
            ):
                x_q, x_sc = fp8_linear_op.quantize_fp8_activations(
                    local_in.to(torch.bfloat16).contiguous()
                )
                fc_partial = fp8_linear_op.prequantized_fp8_matmul(
                    x_q, x_sc, self._local_fc_weight_fp8, self._local_fc_weight_scale
                )
            else:
                fc_partial = torch.matmul(local_in, self._local_fc_weight)
            target_hidden = tensor_model_parallel_all_reduce(fc_partial)
        elif hasattr(self.draft_model, "combine_hidden_states"):
            target_hidden = self.draft_model.combine_hidden_states(target_hidden)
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
            kw_stack = torch.stack(kw, dim=0).view(L, 1, 1, hd)
            eps = self_model.layers[0].self_attn.k_norm.variance_epsilon
            all_k_f32 = all_k.float()
            variance = all_k_f32.pow(2).mean(-1, keepdim=True)
            all_k_normed = (
                all_k_f32 * torch.rsqrt(variance + eps) * kw_stack.float()
            ).to(all_k.dtype)
        else:
            all_k_normed = all_k

        # Apply rotary_emb once across all layers on K only (rotating a zero
        # dummy Q is a no-op), then reuse a single [num_ctx, nq, hd] zeros buffer.
        all_k_flat2 = all_k_normed.view(L * num_ctx, nkv, hd)
        positions_repeated = positions.repeat(L)
        roped_k_flat, _ = self_model.layers[0].self_attn.rotary_emb(
            positions_repeated, all_k_flat2, None
        )
        roped_k_all = roped_k_flat.view(L, num_ctx, nkv, hd)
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
            if use_sw1:
                attn_impl.sliding_window = 1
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

        return hidden_states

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
