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
"""MiniMax M3.1 DSpark drafter on TPU.

The checkpoint's ``dspark/`` folder holds a 5-layer dense block drafter: the
Qwen3 DSpark design (context K/V projected from five target layers, a
non-causal query block, Markov and confidence heads) built from MiniMax M3
layers. Against the Qwen3 drafter it changes the norms to Gemma RMSNorm
(``x * (1 + w)``), RoPE to partial NeoX (64 of 128 dims), and the MLP to the
dense SwiGLU-OAI one. Embedding and LM head are shared with the target.

Served by the TPU `DSparkProposer`; the context K/V write is model-owned
(`tpu_precompute_and_store_context_kv`) because the generic one assumes plain
RMSNorm and an unquantized fused K/V weight.
"""

import copy
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
)
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Attention,
    DFlashQwen3DecoderLayer,
    _resolve_layer_attention,
)
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.models.utils import maybe_prefix

try:
    from vllm.transformers_utils.configs.minimax_m3 import MiniMaxM3TextConfig
except ImportError:  # vLLM >= 0.34 takes the text config from transformers.
    from transformers import MiniMaxM3VLTextConfig as MiniMaxM3TextConfig

from vllm_torchtpu.layers.core.quant_methods import get_tpu_quant_method
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import cp_draft_attention, envs
from vllm_torchtpu.models.minimax_m3.experimental.attention import rope_parameters_of
from vllm_torchtpu.models.minimax_m3.experimental.collectives import pallas_all_reduce
from vllm_torchtpu.models.minimax_m3.experimental.moe import MiniMaxM3MLP
from vllm_torchtpu.models.minimax_m3.experimental.quant import QUANT_METHOD

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

logger = init_logger(__name__)

ARCHITECTURE = "DSparkMiniMaxDraftModel"
_MODEL_TYPE = "minimax_m3_dspark"
# Checkpoint tensor names: language_model.model.dspark.<module>.
CHECKPOINT_PREFIX = "language_model.model.dspark."


def configure_dspark_draft(speculative_config: "SpeculativeConfig") -> None:
    """Point the draft config at this drafter. Idempotent.

    vLLM 0.32 knows no MiniMax DSpark: it promotes the draft's ``text_config``
    as if it were a MiniMax MTP head, then (unknown DSpark architecture) tags
    it as the DeepSeek-V4 DSpark draft. Undo both, as later vLLM does: keep
    the text config, the MiniMax DSpark architecture, non-causal block
    attention, and the checkpoint's MXFP8 quantization on the TPU config.
    """
    if speculative_config.method != "dspark":
        raise NotImplementedError(
            "MiniMax M3 on TPU supports only the checkpoint's DSpark drafter "
            f"(speculative method 'dspark'), got {speculative_config.method!r}."
        )
    draft_model_config = speculative_config.draft_model_config
    hf_config = draft_model_config.hf_config
    if (text_config := getattr(hf_config, "text_config", None)) is not None:
        quantization_config = getattr(hf_config, "quantization_config", None)
        hf_config = text_config
        if getattr(hf_config, "quantization_config", None) is None:
            hf_config.quantization_config = quantization_config
    if not isinstance(hf_config, MiniMaxM3TextConfig) or not getattr(
        hf_config, "dspark_target_layer_ids", None
    ):
        raise NotImplementedError(
            "MiniMax M3 DSpark on TPU needs the checkpoint's dspark/ draft "
            f"(architecture {ARCHITECTURE}); got model "
            f"{draft_model_config.model!r}."
        )
    dflash_config = dict(getattr(hf_config, "dflash_config", None) or {})
    # The query block attends to itself bidirectionally.
    dflash_config.setdefault("causal", False)
    # pyrefly: ignore[read-only]
    hf_config.model_type = _MODEL_TYPE
    hf_config.architectures = [ARCHITECTURE]
    hf_config.dflash_config = dflash_config
    hf_config.markov_rank = hf_config.dspark_markov_rank
    draft_model_config.hf_config = hf_config
    quantization_config = getattr(hf_config, "quantization_config", None) or {}
    if quantization_config.get("quant_method") == QUANT_METHOD:
        draft_model_config.quantization = get_tpu_quant_method(QUANT_METHOD)
    speculative_config.update_arch_()


def _per_head_norm(x: torch.Tensor, norm: nn.Module, head_dim: int) -> torch.Tensor:
    return norm(x.reshape(-1, head_dim)).reshape(x.shape)


class MiniMaxM3DSparkAttention(DFlashQwen3Attention):
    """Full GQA attention with Gemma q/k norms and partial NeoX RoPE.

    The inherited forward (qkv -> per-head norms -> RoPE -> attention ->
    o_proj) applies unchanged once the norms are Gemma ones.
    """

    def __init__(
        self,
        config: MiniMaxM3TextConfig,
        sliding_window: int | None,
        causal: bool,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        if (
            cache_config is not None
            and cache_config.cache_dtype == "int4_per_token_head"
        ):
            # Only the target's MSA caches are 4-bit; the draft's KV stays fp8.
            cache_config = copy.copy(cache_config)
            cache_config.cache_dtype = "fp8"
        super().__init__(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_parameters=rope_parameters_of(config),
            max_position=config.max_position_embeddings,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            sliding_window=sliding_window,
            causal=causal,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        # pyrefly: ignore[bad-assignment]
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # pyrefly: ignore[bad-assignment]
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)


class MiniMaxM3DSparkDecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: MiniMaxM3TextConfig,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        if not getattr(config, "dspark_use_dense_ffn", False):
            raise NotImplementedError("MiniMax DSpark supports dense FFN drafts only.")
        self.hidden_size = config.hidden_size
        # pyrefly: ignore[bad-argument-type]
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)
        self.self_attn = MiniMaxM3DSparkAttention(
            config,
            sliding_window=sliding_window,
            causal=causal,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        # pyrefly: ignore[bad-assignment]
        self.mlp = MiniMaxM3MLP(
            config,
            config.dspark_ffn_hidden_size,
            quant_config,
            prefix=f"{prefix}.mlp",
        )
        hidden_size, eps = config.hidden_size, config.rms_norm_eps
        # pyrefly: ignore[bad-assignment]
        self.input_layernorm = GemmaRMSNorm(hidden_size, eps=eps)
        # pyrefly: ignore[bad-assignment]
        self.post_attention_layernorm = GemmaRMSNorm(hidden_size, eps=eps)


def _flipped_weight(linear: nn.Module, dtype: torch.dtype) -> torch.Tensor | None:
    """The ``[n_in, n_out]`` weight of a bias-free linear whose apply is a
    plain ``matmul(x, weight)`` (unquantized, or MXFP8 dequantized to
    ``dtype`` at load, both flipped after loading), else None."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    if getattr(linear, "bias", None) is not None:
        return None
    if not getattr(linear, WEIGHT_FLIPPED_ATTR, False):
        return None
    # A quantized weight keeps a separate scale (e.g. the fp8 method).
    if hasattr(linear, "weight_scale") or linear.weight.dtype != dtype:
        return None
    # pyrefly: ignore[bad-return]
    return linear.weight


def _column_parallel(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``linear(x)`` for a TP-replicated linear: each rank computes 1/tp of the
    output columns, reading 1/tp of the weight, then the ranks all-gather."""
    weight = _flipped_weight(linear, x.dtype)
    tp = get_tensor_model_parallel_world_size()
    if weight is None or tp == 1 or weight.shape[1] % tp:
        return linear(x)
    cols = weight.shape[1] // tp
    start = get_tensor_model_parallel_rank() * cols
    part = torch.matmul(x, weight[:, start : start + cols])
    # Compiled per shape (dynamic=False): `tp_all_gather` picks the Pallas
    # small all-gather (TPU_TP_PALLAS_SMALL_ALL_GATHER) per traced size.
    return pallas_all_reduce.tp_all_gather(part, dim=-1)


def _context_kv(attn: nn.Module, context: torch.Tensor):
    """A draft layer's K and V of the context tokens. Only the qkv_proj's K/V
    columns when its weight is a plain matrix: the Q columns would be
    discarded (1024 of this rank's 1280 for MiniMax-M3's draft at TP8)."""
    # pyrefly: ignore[bad-argument-type]
    weight = _flipped_weight(attn.qkv_proj, context.dtype)
    if weight is None:
        # pyrefly: ignore[not-callable]
        qkv, _ = attn.qkv_proj(context)
        kv = qkv[:, attn.q_size :]
    else:
        kv = torch.matmul(context, weight[:, attn.q_size :])
    return kv.split([attn.kv_size, attn.kv_size], dim=-1)


class MiniMaxM3DSparkModel(Qwen3DSparkModel):
    decoder_layer_cls = MiniMaxM3DSparkDecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        hidden_size, eps = self.config.hidden_size, self.config.rms_norm_eps
        # pyrefly: ignore[bad-assignment]
        self.hidden_norm = GemmaRMSNorm(hidden_size, eps=eps)
        # pyrefly: ignore[bad-assignment]
        self.norm = GemmaRMSNorm(hidden_size, eps=eps)
        # One write op for every layer's sharded context K/V
        # (`cp_draft_attention.write_layers_op`), set by `prepare_draft_kv_write`.
        self._one_kv_write_op = None
        # TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT: every layer's K/V columns of
        # qkv_proj side by side ([hidden, layers * 2 * kv_size]), set by
        # `prepare_draft_kv_write` when each is a plain matrix: one matmul for
        # all layers' context K/V.
        self.register_buffer("context_kv_weight", None, persistent=False)

    def prepare_draft_kv_write(self) -> None:
        """With TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE, build the all-layer sharded
        context K/V write (outside any compiled forward) when every layer
        keeps its KV DCP-sharded with the same sharding."""
        if not envs.TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE:
            return
        configs = set()
        for layer in self.layers:
            # pyrefly: ignore[missing-attribute]
            impl = layer.self_attn.attn.impl
            cfg = getattr(impl, "sharded_draft_dcp", None)
            if cfg is None or getattr(impl, "num_kv_heads", None) != 1:
                configs.add(None)
                continue
            configs.add(
                (
                    cfg["dcp"],
                    min(cfg["dcp"], cfg["kv_head_replicas"]),
                    cfg["k_scale"],
                    cfg["v_scale"],
                )
            )
        if len(configs) != 1 or None in configs:
            logger.info(
                "MiniMax DSpark: TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE set but the "
                "draft layers' KV is not uniformly DCP-sharded; per-layer writes."
            )
            return
        self._one_kv_write_op = cp_draft_attention.write_layers_op(
            # pyrefly: ignore[not-iterable]
            *configs.pop(),
            len(self.layers),
        )
        logger.info(
            "MiniMax DSpark: one sharded context K/V write for %d draft layers.",
            len(self.layers),
        )
        if envs.TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT:
            weights = []
            for layer in self.layers:
                attn = layer.self_attn
                # pyrefly: ignore[missing-attribute]
                weight = _flipped_weight(attn.qkv_proj, torch.bfloat16)
                if weight is None:
                    return
                # pyrefly: ignore[missing-attribute]
                weights.append(weight[:, attn.q_size :])
            self.context_kv_weight = torch.cat(weights, dim=1)
            logger.info(
                "MiniMax DSpark: one context K/V matmul for %d draft layers "
                "(TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT).",
                len(self.layers),
            )

    def _layers_context_kv(self, context: torch.Tensor) -> list:
        """Each layer's context ``(k, v)``, from one matmul when
        `context_kv_weight` is set."""
        weight = self.context_kv_weight
        if weight is None or weight.dtype != context.dtype:
            # pyrefly: ignore[bad-argument-type]
            return [_context_kv(layer.self_attn, context) for layer in self.layers]
        kv = torch.matmul(context, weight)
        # pyrefly: ignore[missing-attribute]
        sizes = [layer.self_attn.kv_size for layer in self.layers for _ in "kv"]
        parts = kv.split(sizes, dim=-1)
        return list(zip(parts[0::2], parts[1::2], strict=True))

    def _write_context_kv_one_op(self, context, positions, metadata) -> None:
        """Every layer's own-head context K/V through the one all-layer write."""
        keys, values = [], []
        for layer, (k, v) in zip(
            self.layers, self._layers_context_kv(context), strict=True
        ):
            attn = layer.self_attn
            # pyrefly: ignore[missing-attribute]
            k = _per_head_norm(k, attn.k_norm, attn.head_dim)
            # pyrefly: ignore[missing-attribute]
            k, _ = attn.rotary_emb(positions, k, None)
            # pyrefly: ignore[missing-attribute]
            impl = attn.attn.impl
            shape = (context.shape[0], impl.num_kv_heads, impl.head_size)
            keys.append(k.reshape(shape))
            values.append(v.reshape(shape))
        # pyrefly: ignore[missing-attribute]
        attns = [layer.self_attn.attn for layer in self.layers]
        cp_draft_attention.write_layers_with_dcp(
            keys=torch.stack(keys),
            values=torch.stack(values),
            kv_caches=[attn.kv_cache for attn in attns],
            attn_metadata=metadata,
            dcp_rank=attns[0].draft_dcp_rank,
            op=self._one_kv_write_op,
        )

    def store_context_kv(
        self,
        target_hidden_states: torch.Tensor,
        positions: torch.Tensor,
        metadata: "tuple[AttentionMetadata, ...]",
    ) -> torch.Tensor:
        """Write each draft layer's K/V of the target context tokens.

        context = Gemma-norm(fc(concat(aux states))); per layer, K/V are that
        layer's qkv_proj rows of the context, with K Gemma-normed per head and
        roped at the context positions. fc and the K/V columns of qkv_proj
        contract against their flipped weights directly when those are plain
        matrices (`_flipped_weight`, the same matmul the layers apply), and run
        through their layers otherwise.
        """
        # fc's weight is replicated on every TP rank (360 MiB): split its
        # columns over the ranks rather than read it whole on each.
        context = self.hidden_norm(_column_parallel(self.fc, target_hidden_states))
        num_tokens = context.shape[0]
        if self._one_kv_write_op is not None and all(
            m is metadata[0] for m in metadata
        ):
            self._write_context_kv_one_op(context, positions, metadata[0])
            return context
        for layer, layer_metadata in zip(self.layers, metadata, strict=True):
            attn = layer.self_attn
            # pyrefly: ignore[bad-argument-type]
            k, v = _context_kv(attn, context)
            # pyrefly: ignore[missing-attribute]
            k = _per_head_norm(k, attn.k_norm, attn.head_dim)
            # pyrefly: ignore[missing-attribute]
            k, _ = attn.rotary_emb(positions, k, None)
            # pyrefly: ignore[missing-attribute]
            impl = attn.attn.impl
            if getattr(impl, "sharded_draft_dcp", None) is not None:
                # DCP-sharded draft KV (`cp_draft_attention`): owner ranks write.
                impl.write_sharded_draft_kv(
                    # pyrefly: ignore[missing-attribute]
                    attn.attn,
                    k,
                    v,
                    # pyrefly: ignore[missing-attribute]
                    attn.attn.kv_cache,
                    layer_metadata,
                )
                continue
            # The cache write rides the attention kernel; its output (for an
            # all-zero query) is discarded.
            query = torch.zeros(
                # pyrefly: ignore[missing-attribute]
                (num_tokens, attn.num_heads, attn.head_dim),
                dtype=context.dtype,
                device=context.device,
            )
            impl.forward(
                # pyrefly: ignore[missing-attribute]
                layer=attn.attn,
                query=query,
                # pyrefly: ignore[missing-attribute]
                key=k.reshape(num_tokens, attn.num_kv_heads, attn.head_dim),
                # pyrefly: ignore[missing-attribute]
                value=v.reshape(num_tokens, attn.num_kv_heads, attn.head_dim),
                # pyrefly: ignore[missing-attribute]
                kv_cache=attn.attn.kv_cache,
                attn_metadata=layer_metadata,
            )
        return context


class MiniMaxM3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """Registry entry for ``architectures=DSparkMiniMaxDraftModel``."""

    # Under DCP the draft's sliding-window KV is sharded over the group like
    # the target's (`cp_draft_attention`) once DFlash asks the drafter for
    # its DCP attention (`make_draft_dcp_attention`); until then it is whole
    # per rank.
    shards_draft_kv_over_dcp = True

    def make_draft_dcp_attention(
        self,
        layer: nn.Module,
        attn_impl,
        *,
        dcp: int,
        kv_head_replicas: int,
        max_query_len: int,
    ):
        """The drafter's DCP attention (not called by DFlash yet): sliding-window
        layers keep their KV DCP-sharded (``additional_config.draft_kv_over_dcp``:
        auto / sharded shard, replicated keeps it whole), as in the served
        reference.

        Reads the config this draft was built with, not the global one: the
        async drafter sets its attention up outside `set_current_vllm_config`."""
        from vllm_torchtpu.models.minimax_m3.experimental import draft_dcp

        mode = draft_dcp.draft_kv_mode(self._vllm_config)
        if attn_impl.sliding_window is None or dcp <= 1 or mode == "replicated":
            return None
        return draft_dcp.MiniMaxCpDraftAttention(
            layer,
            attn_impl,
            dcp=dcp,
            kv_head_replicas=kv_head_replicas,
            max_query_len=max_query_len,
            # `DFlashProposer._get_static_attn_tensors`: block_size rows each.
            uniform_blocks=True,
        )

    def prepare_sharded_context_kv(self, group, dcp: int, kv_head_replicas: int):
        """Once the layers are set up under DCP: the all-layer sharded context
        K/V write (TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE)."""
        prepare_kv_write = getattr(self.model, "prepare_draft_kv_write", None)
        if callable(prepare_kv_write):
            prepare_kv_write()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        # `make_draft_dcp_attention` runs after load, outside the global config.
        self._vllm_config = vllm_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.config.draft_vocab_size = self.config.vocab_size
        # pyrefly: ignore[bad-assignment]
        self.model = MiniMaxM3DSparkModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=vllm_config.model_config.get_total_num_hidden_layers(),
        )
        # Replaced by the target's LM head once the draft loads.
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.target_vocab_size = vllm_config.model_config.get_vocab_size()
        self.draft_id_to_target_id = None

    def tpu_precompute_and_store_context_kv(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        metadata: "tuple[AttentionMetadata, ...]",
    ) -> torch.Tensor:
        # pyrefly: ignore[not-callable]
        return self.model.store_context_kv(hidden_states, positions, metadata)

    @staticmethod
    def _rename_checkpoint_weights(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            name = name.removeprefix(CHECKPOINT_PREFIX)
            name = name.replace(".decoder_layer.", ".")
            if name.startswith("final_norm."):
                name = "norm." + name.removeprefix("final_norm.")
            # The E8M0 block scales multiply despite the name.
            name = name.replace(".weight_scale_inv", ".weight_scale")
            yield name, tensor

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        super().load_weights(self._rename_checkpoint_weights(weights))
