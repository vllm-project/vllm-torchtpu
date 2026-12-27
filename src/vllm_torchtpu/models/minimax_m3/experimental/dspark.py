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
import torch.nn.functional as F
from torch import nn
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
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
from vllm.transformers_utils.configs.minimax_m3 import MiniMaxM3TextConfig

from vllm_torchtpu import envs  # experimental-env-read: shared lever (envs.py)
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter import cp_draft_attention, lm_head_stream
from vllm_torchtpu.layers.core.quant_methods import get_tpu_quant_method
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import norm_hoist, nvfp4_dense
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.moe import MiniMaxM3MLP
from vllm_torchtpu.models.minimax_m3.experimental.quant import QUANT_METHOD
from vllm_torchtpu.spec_decode.vocab_parallel_argmax import (
    MAX_VOCAB_FOR_FLOAT_IDS,
    reduce_shard_argmax_pairs,
    shard_argmax_pair,
)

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
    o_proj) applies once the norms are Gemma ones; `forward` repeats its steps
    after the projection for a qkv computed elsewhere.
    """

    v_scale = None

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
            rope_parameters={
                "rope_theta": config.rope_theta,
                "partial_rotary_factor": config.partial_rotary_factor,
            },
            max_position=config.max_position_embeddings,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            sliding_window=sliding_window,
            causal=causal,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None,
        qkv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The inherited forward; with ``qkv`` (this rank's qkv_proj columns,
        TPU_DSPARK_DRAFT_AR_QKV) the steps of `DFlashQwen3Attention.forward`
        after its projection, which this must follow."""
        if qkv is None:
            return super().forward(positions, hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = _per_head_norm(q, self.q_norm, self.head_dim)
        k = _per_head_norm(k, self.k_norm, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        if self.v_scale is not None:
            v = v * self.v_scale
        output, _ = self.o_proj(self.attn(q, k, v))
        return output


class MiniMaxM3DSparkDecoderLayer(DFlashQwen3DecoderLayer):
    _ar_mlp_op = None
    _ar_qkv_op = None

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
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)
        self.self_attn = MiniMaxM3DSparkAttention(
            config,
            sliding_window=sliding_window,
            causal=causal,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = MiniMaxM3MLP(
            config,
            config.dspark_ffn_hidden_size,
            quant_config,
            prefix=f"{prefix}.mlp",
        )
        hidden_size, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = GemmaRMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = GemmaRMSNorm(hidden_size, eps=eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = self._ar_mlp_op
        if op is None:
            return super().forward(positions, hidden_states, residual)
        # TPU_DSPARK_DRAFT_AR_MLP (`dspark_ar_mlp.arm`): o_proj leaves its TP
        # partial; one op reduces it and runs the residual add, the
        # post-attention norm and the MLP, whose partial is reduced here.
        if residual is not None:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        partial = self.self_attn(positions=positions, hidden_states=hidden_states)
        # The MLP's flipped bf16 [in, out] weights (checked at arm).
        y, residual = op(
            partial,
            residual,
            self._ar_mlp_norm_w,
            self.mlp.gate_up_proj.weight,
            self.mlp.down_proj.weight,
            self._mesh_rank,
        )
        return tensor_model_parallel_all_reduce(y), residual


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
    return linear.weight


def _column_parallel(
    linear: nn.Module, x: torch.Tensor, gather=None, rank=None
) -> torch.Tensor:
    """``linear(x)`` for a TP-replicated linear: each rank computes 1/tp of the
    output columns, reading 1/tp of the weight, then the ranks all-gather.
    ``gather``: a `dspark_context_gather.ContextGather` (``rank``: its mesh
    index tensor); where it applies, each rank computes the chunk it owns and
    the RH all-gather assembles them."""
    weight = _flipped_weight(linear, x.dtype)
    tp = get_tensor_model_parallel_world_size()
    if weight is None or tp == 1 or weight.shape[1] % tp:
        return linear(x)
    cols = weight.shape[1] // tp
    if (
        gather is not None
        and x.dtype == torch.bfloat16
        and gather.applies(x.shape[0], cols)
    ):
        start = gather.chunk * cols
        return gather.op(torch.matmul(x, weight[:, start : start + cols]), rank)
    start = get_tensor_model_parallel_rank() * cols
    part = torch.matmul(x, weight[:, start : start + cols])
    # Compiled per shape (dynamic=False): `tp_all_gather` picks the Pallas
    # small all-gather (TPU_TP_PALLAS_SMALL_ALL_GATHER) per traced size.
    return pallas_all_reduce.tp_all_gather(part, dim=-1)


def _context_kv(attn: nn.Module, context: torch.Tensor):
    """A draft layer's K and V of the context tokens. Only the qkv_proj's K/V
    columns when its weight is a plain matrix: the Q columns would be
    discarded (1024 of this rank's 1280 for MiniMax-M3's draft at TP8)."""
    weight = _flipped_weight(attn.qkv_proj, context.dtype)
    if weight is None:
        qkv, _ = attn.qkv_proj(context)
        kv = qkv[:, attn.q_size :]
    else:
        kv = torch.matmul(context, weight[:, attn.q_size :])
    return kv.split([attn.kv_size, attn.kv_size], dim=-1)


class _ColumnBlockMethod:
    """A bias-free linear's apply over a weight stored as ``[n, n_in,
    n_out / n]`` column blocks (TPU_DSPARK_DRAFT_MLP_COL_CHUNKS): one matmul
    per block, joined along the output columns. Each output column is the same
    contraction over the whole input dim as ``x @ weight``."""

    def __init__(self, inner):
        self.inner = inner

    def apply(self, layer, x, bias=None):
        blocks = layer.weight
        assert bias is None
        return torch.cat(
            [torch.matmul(x, blocks[i]) for i in range(blocks.shape[0])], dim=-1
        )

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _split_columns(linear: nn.Module, chunks: int) -> bool:
    """Re-store ``linear``'s plain ``[n_in, n_out]`` bf16 weight as ``chunks``
    contiguous column blocks and route its apply through them. In place: the
    weight's bytes are not duplicated. False (unchanged) when the weight is not
    a plain matrix or its columns do not split into 128-lane blocks."""
    from vllm.model_executor.utils import replace_parameter

    weight = _flipped_weight(linear, torch.bfloat16)
    if weight is None or weight.dim() != 2:
        return False
    n_in, n_out = weight.shape
    if n_out % (chunks * 128):
        return False
    blocks = weight.view(n_in, chunks, n_out // chunks).permute(1, 0, 2).contiguous()
    replace_parameter(linear, "weight", torch.nn.Parameter(blocks, requires_grad=False))
    linear.quant_method = _ColumnBlockMethod(linear.quant_method)
    return True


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
        self.hidden_norm = GemmaRMSNorm(hidden_size, eps=eps)
        self.norm = GemmaRMSNorm(hidden_size, eps=eps)
        # One write op for every layer's sharded context K/V
        # (`cp_draft_attention.write_layers_op`), set by `prepare_draft_kv_write`.
        self._one_kv_write_op = None
        # dspark_context_kv_cat: every layer's K/V columns of
        # qkv_proj side by side ([hidden, layers * 2 * kv_size]), set by
        # `prepare_draft_kv_write` when each is a plain matrix: one matmul for
        # all layers' context K/V.
        self.register_buffer("context_kv_weight", None, persistent=False)
        # TPU_DSPARK_CONTEXT_RH_GATHER (`dspark_context_gather.arm`).
        self.context_gather = None
        self.register_buffer("_mesh_rank", None, persistent=False)
        # pp_draft_kv_head_major: a pipeline producer writes its context K/V
        # head-major (`ops.draft_kv`), the decode page order, for Raiden.
        self.head_major_kv_write = (
            vllm_config.parallel_config.pipeline_parallel_size > 1
            and bool(model_plan.value("pp_draft_kv_head_major"))
        )

    def forward(self, *args, **kwargs):
        """The DSpark backbone forward with every all-reduce in it (the
        embedding's and the layers' o_proj / down_proj) on the draft op
        (`pallas_all_reduce.enter_draft_scope`): never the int8 payload modes
        the target may take, so the draft keeps the precision it ships in."""
        prev = pallas_all_reduce.enter_draft_scope()
        try:
            if self.layers[-1]._ar_qkv_op is None:
                return super().forward(*args, **kwargs)
            return self._forward_ar_fused(*args, **kwargs)
        finally:
            pallas_all_reduce.exit_draft_scope(prev)

    def _forward_ar_fused(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The backbone with TPU_DSPARK_DRAFT_AR_MLP and _AR_QKV armed
        (`dspark_ar_mlp`): each layer's MLP partial is reduced by the next
        layer's qkv op (all-reduce, residual add, input norm, qkv_proj), the
        last one here before the final norm."""
        hidden = (
            self.embed_input_ids(input_ids) if input_embeds is None else input_embeds
        )
        residual, partial = hidden, None
        for layer in self.layers:
            attn, rank = layer.self_attn, layer._mesh_rank
            if partial is None:
                out = attn(positions, layer.input_layernorm(hidden))
            else:
                # The flipped bf16 [hidden, n] qkv_proj weight (checked at arm).
                qkv, residual = layer._ar_qkv_op(
                    partial, residual, layer._ar_qkv_norm_w, attn.qkv_proj.weight, rank
                )
                out = attn(positions, None, qkv=qkv)
            partial, residual = layer._ar_mlp_op(
                out,
                residual,
                layer._ar_mlp_norm_w,
                layer.mlp.gate_up_proj.weight,
                layer.mlp.down_proj.weight,
                rank,
            )
        hidden, _ = self.norm(tensor_model_parallel_all_reduce(partial), residual)
        return hidden
    def split_mlp_columns(self, chunks: int) -> int:
        """TPU_DSPARK_DRAFT_MLP_COL_CHUNKS: every draft layer's gate_up and
        down weight as ``chunks`` column blocks. Call once after loading,
        before any draft program compiles. Returns the linears split."""
        if chunks <= 1:
            return 0
        done = 0
        for layer in self.layers:
            for linear in (layer.mlp.gate_up_proj, layer.mlp.down_proj):
                done += _split_columns(linear, chunks)
        logger.info(
            "MiniMax DSpark: %d draft MLP linears stored as %d column blocks "
            "(TPU_DSPARK_DRAFT_MLP_COL_CHUNKS).",
            done,
            chunks,
        )
        return done

    def prepare_draft_kv_write(self) -> None:
        """With dspark_one_kv_write, build the all-layer sharded
        context K/V write (outside any compiled forward) when every layer
        keeps its KV DCP-sharded with the same sharding. With
        pp_draft_kv_head_major, build the head-major write ops instead."""
        if self.head_major_kv_write:
            from vllm_torchtpu.models.minimax_m3.experimental.ops import draft_kv

            for layer in self.layers:
                draft_kv.prepare(layer.self_attn.attn)
            logger.info(
                "MiniMax DSpark: head-major draft KV writes for %d draft layers "
                "(pp_draft_kv_head_major).",
                len(self.layers),
            )
            return
        if not (
            model_plan.value("dspark_one_kv_write")
            or envs.TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE  # experimental-env-read: shared lever (envs.py)
        ):
            return
        configs = set()
        for layer in self.layers:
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
                "MiniMax DSpark: dspark_one_kv_write set but the "
                "draft layers' KV is not uniformly DCP-sharded; per-layer writes."
            )
            return
        self._one_kv_write_op = cp_draft_attention.write_layers_op(
            *configs.pop(), len(self.layers)
        )
        logger.info(
            "MiniMax DSpark: one sharded context K/V write for %d draft layers.",
            len(self.layers),
        )
        if (
            model_plan.value("dspark_context_kv_cat")
            or envs.TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT  # experimental-env-read: shared lever (envs.py)
        ):
            weights = []
            for layer in self.layers:
                attn = layer.self_attn
                weight = _flipped_weight(attn.qkv_proj, torch.bfloat16)
                if weight is None:
                    return
                weights.append(weight[:, attn.q_size :])
            self.context_kv_weight = torch.cat(weights, dim=1)
            logger.info(
                "MiniMax DSpark: one context K/V matmul for %d draft layers "
                "(dspark_context_kv_cat).",
                len(self.layers),
            )

    def _layers_context_kv(self, context: torch.Tensor) -> list:
        """Each layer's context ``(k, v)``, from one matmul when
        `context_kv_weight` is set."""
        weight = self.context_kv_weight
        if weight is None or weight.dtype != context.dtype:
            return [_context_kv(layer.self_attn, context) for layer in self.layers]
        kv = torch.matmul(context, weight)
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
            k = _per_head_norm(k, attn.k_norm, attn.head_dim)
            k, _ = attn.rotary_emb(positions, k, None)
            impl = attn.attn.impl
            shape = (context.shape[0], impl.num_kv_heads, impl.head_size)
            keys.append(k.reshape(shape))
            values.append(v.reshape(shape))
        attns = [layer.self_attn.attn for layer in self.layers]
        cp_draft_attention.write_layers_with_dcp(
            keys=torch.stack(keys),
            values=torch.stack(values),
            kv_caches=[attn.kv_cache for attn in attns],
            attn_metadata=metadata,
            dcp_rank=attns[0].draft_dcp_rank,
            op=self._one_kv_write_op,
            block_tables=attns[0].impl.kernel_block_tables(metadata),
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
        if target_hidden_states.shape[-1] == self.config.hidden_size and (
            len(self.config.dspark_target_layer_ids) > 1
        ):
            # A pipeline producer's context, already fc(concat(h_i)) as the
            # stages' summed f32 products (pp_dspark_carry fc_partial).
            dtype = self.hidden_norm.weight.dtype
            context = self.hidden_norm(target_hidden_states.to(dtype))
        elif target_hidden_states.shape[0] == positions.shape[0]:
            # fc's weight is replicated on every TP rank (360 MiB): split its
            # columns over the ranks rather than read it whole on each.
            context = self.hidden_norm(
                _column_parallel(
                    self.fc,
                    target_hidden_states,
                    self.context_gather,
                    self._mesh_rank,
                )
            )
        else:
            # This rank's rows of the aux states (the target's sequence-
            # parallel steps, `aux_hidden_state_rows`): project and norm them
            # here and gather the one context state, not the five aux states.
            rows = target_hidden_states.shape[0]
            assert rows * get_tensor_model_parallel_world_size() == positions.shape[0]
            context = tensor_model_parallel_all_gather(
                self.hidden_norm(self.fc(target_hidden_states)), 0
            )
        num_tokens = context.shape[0]
        if self._one_kv_write_op is not None and all(
            m is metadata[0] for m in metadata
        ):
            self._write_context_kv_one_op(context, positions, metadata[0])
            return context
        for layer, layer_metadata in zip(self.layers, metadata, strict=True):
            attn = layer.self_attn
            k, v = _context_kv(attn, context)
            k = _per_head_norm(k, attn.k_norm, attn.head_dim)
            k, _ = attn.rotary_emb(positions, k, None)
            impl = attn.attn.impl
            if self.head_major_kv_write:
                from vllm_torchtpu.models.minimax_m3.experimental.ops import (
                    draft_kv,
                )

                draft_kv.write_context_kv(attn.attn, k, v, layer_metadata)
                continue
            if getattr(impl, "sharded_draft_dcp", None) is not None:
                # DCP-sharded draft KV (`cp_draft_attention`): owner ranks write.
                impl.write_sharded_draft_kv(
                    attn.attn, k, v, attn.attn.kv_cache, layer_metadata
                )
                continue
            # The cache write rides the attention kernel; its output (for an
            # all-zero query) is discarded.
            query = torch.zeros(
                (num_tokens, attn.num_heads, attn.head_dim),
                dtype=context.dtype,
                device=context.device,
            )
            impl.forward(
                layer=attn.attn,
                query=query,
                key=k.reshape(num_tokens, attn.num_kv_heads, attn.head_dim),
                value=v.reshape(num_tokens, attn.num_kv_heads, attn.head_dim),
                kv_cache=attn.attn.kv_cache,
                attn_metadata=layer_metadata,
            )
        return context


class MiniMaxM3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """Registry entry for ``architectures=DSparkMiniMaxDraftModel``."""

    # `store_context_kv` projects row-sharded aux states (DFlashProposer).
    takes_row_sharded_aux = True

    # Under DCP the draft's sliding-window KV is sharded over the group like
    # the target's (`layers/adapter/cp_draft_attention`), not whole per rank.
    shards_draft_kv_over_dcp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        # The target's plan (the draft config copies its additional_config).
        model_plan.activate(vllm_config)
        self._vllm_config = vllm_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.config.draft_vocab_size = self.config.vocab_size
        self.model = MiniMaxM3DSparkModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=vllm_config.model_config.get_total_num_hidden_layers(),
        )
        # nvfp4_dense is target-only: the draft's linears never go fp4.
        nvfp4_dense.exclude(self.model)
        # Replaced by the target's LM head once the draft loads.
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.target_vocab_size = vllm_config.model_config.get_vocab_size()
        self.draft_id_to_target_id = None
        # This rank's vocab shard of the Markov head, set by
        # enable_vocab_parallel_markov_argmax() once the LM head is shared.
        self._markov_cast_dtype: torch.dtype | None = None
        self.register_buffer("markov_w2_shard", None, persistent=False)
        self.register_buffer("vocab_shard_start", None, persistent=False)
        self.register_buffer("vocab_shard_pad_mask", None, persistent=False)
        # The armed fused Markov kernel (TPU_DSPARK_MARKOV_KERNEL), or None.
        self._fused_markov = None

    def _vocab_parallel_markov_blocker(self) -> str | None:
        """Why the shard argmax cannot reproduce the gathered argmax, or None."""
        head, processor = self.lm_head, self.logits_processor
        markov_w2 = self.model.markov_head.markov_w2
        shard = getattr(head, "shard_indices", None)
        if head.tp_size <= 1 or shard is None:
            return "the LM head is not vocab-parallel"
        if "_gather_logits" in vars(processor):
            return "the draft is replicated"
        if head.weight.shape[0] != head.num_embeddings_per_partition:
            return "the LM head holds a replicated weight"
        if shard.num_added_elements_padded > 0:
            return "the LM head has added (LoRA) vocab"
        if processor.logits_as_input or processor.soft_cap is not None:
            return "the logits processor transforms the logits"
        if processor.scale != 1.0:
            return f"the logit scale is {processor.scale}"
        if not (
            processor.org_vocab_size == head.org_vocab_size == markov_w2.org_vocab_size
        ):
            return "the LM head, Markov head and logits vocab sizes differ"
        if head.org_vocab_size >= MAX_VOCAB_FOR_FLOAT_IDS:
            return "the vocab is too large for float32 ids"
        if not isinstance(markov_w2.quant_method, UnquantizedEmbeddingMethod):
            return "the Markov head is quantized"
        return None

    def _set_markov_vocab_shard(self, start: int, end: int, width: int) -> None:
        """Keep the Markov head rows of global ids ``[start, end)``, padded with
        zero rows to the LM head's ``width`` local rows, and a mask of the pad
        columns. Every rank gets tensors of the same shapes, so the traced
        program is rank-independent."""
        markov_w2 = self.model.markov_head.markov_w2.weight
        embed_dtype = self.model.markov_head.markov_w1.weight.dtype
        # Mirror LogitsProcessor._apply_head: a head_dtype different from the
        # input's casts both operands before the matmul.
        head_dtype = self.logits_processor.head_dtype
        cast = head_dtype is not None and head_dtype != embed_dtype
        self._markov_cast_dtype = head_dtype if cast else None
        rows = markov_w2[start:end]
        if cast:
            rows = rows.to(head_dtype)
        self.markov_w2_shard = F.pad(rows, (0, 0, 0, width - (end - start)))
        device = markov_w2.device
        # float32, as the (max, id) pairs carry ids (`shard_argmax_pair`).
        self.vocab_shard_start = torch.tensor(start, dtype=torch.float32, device=device)
        if self.lm_head.org_vocab_size_padded == self.lm_head.org_vocab_size:
            self.vocab_shard_pad_mask = None
        else:
            self.vocab_shard_pad_mask = (
                torch.arange(width, device=device) >= end - start
            )

    def enable_vocab_parallel_markov_argmax(self) -> bool:
        """DSparkProposer opt-in: argmax the greedy Markov drafts per vocab
        shard. Call after the target's LM head is shared. Returns False (and
        the proposer keeps the gathered logits) when the shard path could not
        give the same ids."""
        blocker = self._vocab_parallel_markov_blocker()
        if blocker is not None:
            logger.info(
                "MiniMax DSpark: gathering full-vocab draft logits because %s.",
                blocker,
            )
            return False
        shard = self.lm_head.shard_indices
        self._set_markov_vocab_shard(
            shard.org_vocab_start_index,
            shard.org_vocab_end_index,
            self.lm_head.num_embeddings_per_partition,
        )
        return True

    def vocab_parallel_q(self) -> bool:
        """DSparkProposer opt-in (model_plan knob ``dspark_vp_q``): keep
        probabilistic drafting and q on the vocab shards even when the
        verifier reads q."""
        return bool(model_plan.value("dspark_vp_q"))

    def enable_fused_markov(self, k: int) -> bool:
        """DSparkProposer opt-in (TPU_DSPARK_MARKOV_KERNEL), after the shard
        path is on: arm one Pallas call for the K-step greedy chain. Collective
        over the TP group. Returns False when the kernel's arithmetic (bf16
        bias and scores, no pad columns inside the shard, ids = draft ids)
        would not be this head's."""
        blocker = None
        if self.markov_w2_shard is None:
            blocker = "the vocab-parallel Markov shard is off"
        elif self.vocab_shard_pad_mask is not None:
            blocker = "the LM head shard has pad columns"
        elif self._markov_cast_dtype is not None:
            blocker = "the logits processor casts to a head dtype"
        elif self.draft_id_to_target_id is not None:
            blocker = "draft ids are remapped to target ids"
        elif self.markov_w2_shard.dtype != torch.bfloat16:
            blocker = f"the Markov head is {self.markov_w2_shard.dtype}"
        if blocker is not None:
            logger.info("TPU_DSPARK_MARKOV_KERNEL=1 not armed: %s.", blocker)
            return False
        from vllm_torchtpu.spec_decode import markov_kernel_op

        self._fused_markov = markov_kernel_op.arm(
            self.model.markov_head.markov_w1.weight,
            self.markov_w2_shard,
            vs=self.lm_head.num_embeddings_per_partition,
            vocab_start=int(self.vocab_shard_start),
            k=k,
        )
        return self._fused_markov is not None

    @property
    def fused_markov_max_rows(self) -> int:
        from vllm_torchtpu.kernels.collectives.markov_argmax import MAX_ROWS

        return MAX_ROWS

    def arm_after_load(
        self, *, ar_mlp: bool = False, context_rh_gather: bool = False
    ) -> None:
        """Called by the runner after the Pallas all-reduce is armed (the
        runner reads the TPU_DSPARK_* switches): arm the draft AR + norm + MLP
        kernel (`dspark_ar_mlp`) and the context fc's RH gather
        (`dspark_context_gather`), which run over that op's mesh."""
        if ar_mlp:
            from vllm_torchtpu.models.minimax_m3.experimental import dspark_ar_mlp

            dspark_ar_mlp.arm(self)
        if context_rh_gather:
            from vllm_torchtpu.models.minimax_m3.experimental import (
                dspark_context_gather,
            )

            dspark_context_gather.arm(self)

    def markov_draft_fused(
        self, logits_3d: torch.Tensor, prev: torch.Tensor
    ) -> torch.Tensor:
        """``[rows, k]`` greedy drafts from the ``[rows, k, vs]`` logits shard
        and each row's anchor id, equal to k steps of markov_argmax_shard."""
        assert self._fused_markov is not None
        return self._fused_markov.draft(logits_3d, prev)

    def markov_draft_fused_hidden(
        self, hidden_rows: torch.Tensor, prev: torch.Tensor
    ) -> torch.Tensor | None:
        """`markov_draft_fused` of ``compute_draft_logits_shard(hidden_rows)``
        (request-major ``[rows * k, hidden]``) with the LM head fused into the
        Markov op, or None when the head is not on the streaming kernel for
        this many rows (TPU_LM_HEAD_STREAM)."""
        head, fused = self.lm_head, self._fused_markov
        method = head.quant_method
        if (
            fused is None
            or fused.head_op is None
            or not isinstance(method, lm_head_stream.StreamLMHeadMethod)
            or head.bias is not None
            or method.block(hidden_rows.shape[0], hidden_rows, head.weight) is None
            or fused.head_block(hidden_rows) is None
        ):
            return None
        return self._fused_markov.draft_from_hidden(hidden_rows, head.weight, prev)

    def compute_draft_logits_shard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of ``compute_draft_logits`` (pad columns
        included), without the all-gather."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def markov_shard_pair(
        self, logits_shard: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """``[rows, 2]`` (max, global id) of logits + Markov bias on this
        rank's shard. Element for element the same sums as the gathered path:
        the logits are the pre-gather values and the bias columns are the same
        matmul rows."""
        if self._markov_cast_dtype is not None:
            markov_embed = markov_embed.to(self._markov_cast_dtype)
        scores = logits_shard + F.linear(markov_embed, self.markov_w2_shard)
        if self.vocab_shard_pad_mask is not None:
            scores = scores.masked_fill(self.vocab_shard_pad_mask, float("-inf"))
        return shard_argmax_pair(scores, self.vocab_shard_start)

    def markov_bias_shard(self, markov_embed: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of ``markov_bias`` (pad columns zero): the
        same matmul rows as the gathered bias, for probabilistic drafting on
        the shard (`dspark._probabilistic_markov_shard`)."""
        if self._markov_cast_dtype is not None:
            markov_embed = markov_embed.to(self._markov_cast_dtype)
        return F.linear(markov_embed, self.markov_w2_shard)

    def markov_argmax_shard(
        self, logits_shard: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """Draft-vocab ids equal to ``(compute_draft_logits + markov_bias)
        .argmax(-1)``, exchanging one (max, id) pair per rank and row."""
        pair = self.markov_shard_pair(logits_shard, markov_embed)
        gathered = tensor_model_parallel_all_gather(pair, dim=-1)
        return reduce_shard_argmax_pairs(gathered, self.lm_head.tp_size)

    def process_weights_after_loading(self) -> None:
        """Model-level post-load hook, as the target's: the Gemma RMSNorms'
        ``1 + w`` once (norm_weight_hoist) instead of an XLA
        fusion per norm per draft forward and context K/V write."""
        if model_plan.value("norm_weight_hoist"):
            norm_hoist.hoist(self.model)

    def context_input_shapes(self) -> list[tuple[int, torch.dtype]] | None:
        """``(width, dtype)`` of each aux state the context KV update takes,
        for the proposer's warmup dummies: one f32 ``hidden``-wide partial
        sum on a pipeline producer with pp_dspark_carry fc_partial; None
        (one model-dtype state per target layer) otherwise."""
        from vllm_torchtpu.models.minimax_m3.experimental import pp

        if pp.carry(self._vllm_config) != "fc_partial":
            return None
        return [(self.config.hidden_size, torch.float32)]

    def tpu_precompute_and_store_context_kv(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        metadata: "tuple[AttentionMetadata, ...]",
    ) -> torch.Tensor:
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
