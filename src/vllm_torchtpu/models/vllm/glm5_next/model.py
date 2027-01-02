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
"""GLM-5.3-Flash (`zai-org/GLM-5.3-Flash`) text model for TorchTPU.

Consumes `transformers.Glm5NextTextConfig` (`model_config.hf_text_config`):

1. KDA linear-attention layers (`layer_types[i] == "linear_attention"`) run
   the Kimi KDA ops through `Glm53TpuKimiDeltaAttention`, on the unified
   block pool or on per-layer conv / recurrent state caches.
2. The other layers are NoPE multi-head latent attention (`q_lora_rank`,
   `kv_lora_rank`, `qk_rope_head_dim=0`). Under `VLLM_TPU_GLM53_MLA_IMPL=dsa`
   (default for checkpoints with `index_topk`), the kpool sparse attention
   indexer (`index_topk`, `index_kpool`) selects the tokens each query attends
   to (`dsa_indexer`) and NoPE-only sparse MLA attends over them. Under
   `absorbed`, the indexer is skipped and absorbed MLA attends densely.
3. Manifold-constrained hyper-connections (mHC, `hc_mult` residual streams)
   around both sublayers of every decoder layer, on the DeepSeek-V4 mHC
   Pallas kernels (each post fused into the next pre), followed by GLM's
   weighted sublayer RMSNorm.
4. Dense clamped-SwiGLU MLPs on the first layers (`mlp_layer_types`), then
   MoE layers with sigmoid `noaux_tc` routing, one shared expert and the same
   clamped SwiGLU in every expert, on vLLM's `FusedMoE` and the TPU MoE
   kernels.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import torch
import torch.nn.functional as F
from torch import nn
from torch_tpu._internal import pallas
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsPP
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import ep_group_is_tp_group
from vllm_torchtpu.distributed.row_chunked_all_reduce import (
    project_in_row_chunks,
    row_chunks,
)
from vllm_torchtpu.glm53_dsa_pool_layout import glm53_dsa_layout_for_config
from vllm_torchtpu.kernels.deepseek_v4.mhc import utils as mhc_utils
from vllm_torchtpu.layers.adapter import fused_moe_decode
from vllm_torchtpu.layers.adapter.custom_ops import glm53_kda_tpu
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    _TOPK_ROWS_UPDATE_OP,
    VllmTPUMLAAttention,
)
from vllm_torchtpu.layers.adapter.custom_ops.uninitialized_op import (
    prebuild_uninitialized_rows_op,
)
from vllm_torchtpu.layers.core.attention_interface import (
    sparse_mla_nope_row_split_applies,
)
from vllm_torchtpu.logger import init_logger

from .config import (
    MLA_IMPL_DSA,
    glm53_mla_impl,
    glm53_mla_rope_dim,
)
from .dsa_indexer import Glm53DsaIndexer, dsa_row_mesh, project_rows

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_mhc_op import (  # noqa: E501
        MHCGatedOps,
    )

logger = init_logger(__name__)


# Checkpoint (unfused) -> vLLM fused module names. Also consumed by the FP8
# config (`is_layer_skipped`) to see that the fused KDA projection is BF16.
PACKED_MODULES_MAPPING: dict[str, list[str]] = {
    "in_proj_qkvgfab": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj"],
    "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}

# (fused vLLM param component, checkpoint component, shard id). The shard ids
# follow the Kimi KDA layer's `in_proj_qkvgfab` (q, k, v, beta, f_a) and its
# fused `conv1d` (q, k, v).
STACKED_PARAMS_MAPPING: tuple[tuple[str, str, int], ...] = (
    (".in_proj_qkvgfab", ".q_proj", 0),
    (".in_proj_qkvgfab", ".k_proj", 1),
    (".in_proj_qkvgfab", ".v_proj", 2),
    (".in_proj_qkvgfab", ".b_proj", 3),
    (".in_proj_qkvgfab", ".f_a_proj", 4),
    (".conv1d", ".q_conv1d", 0),
    (".conv1d", ".k_conv1d", 1),
    (".conv1d", ".v_conv1d", 2),
    (".gate_up_proj", ".gate_proj", 0),
    (".gate_up_proj", ".up_proj", 1),
)

EXPERT_WEIGHT_RE = re.compile(
    r"^(?P<prefix>.+\.mlp\.experts\.)(?P<expert>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<suffix>weight(?:_scale_inv)?)$"
)
# checkpoint projection -> (FusedMoE param family, FusedMoE shard id)
EXPERT_SHARDS: dict[str, tuple[str, str]] = {
    "gate_proj": ("w13", "w1"),
    "up_proj": ("w13", "w3"),
    "down_proj": ("w2", "w2"),
}
_LAYER_IDX_RE = re.compile(r"^model\.layers\.(\d+)\.")
_CKPT_RENAMES: tuple[tuple[str, str], ...] = (
    (".hc_attn_fn", ".attn_hc.fn"),
    (".hc_attn_base", ".attn_hc.base"),
    (".hc_attn_scale", ".attn_hc.scale"),
    (".hc_ffn_fn", ".ffn_hc.fn"),
    (".hc_ffn_base", ".ffn_hc.base"),
    (".hc_ffn_scale", ".ffn_hc.scale"),
    (".input_layernorm.weight", ".attn_hc.sublayer_norm_weight"),
    (".post_attention_layernorm.weight", ".ffn_hc.sublayer_norm_weight"),
)


def normalize_glm53_checkpoint_name(
    name: str, num_hidden_layers: int, *, keep_indexer: bool | None = None
) -> str | None:
    """Maps a GLM-5.3-Flash checkpoint tensor name into this model's namespace.

    Returns None for tensors that text serving does not use: the vision tower,
    the MTP layers (`layers.{num_hidden_layers}` and up), `rotary_emb.inv_freq`
    and, unless the MLA layers run the indexer (`keep_indexer`, default: the
    "dsa" impl), the sparse attention indexer.
    """
    if keep_indexer is None:
        keep_indexer = glm53_mla_impl() == MLA_IMPL_DSA
    if name.startswith(("model.visual.", "visual.")):
        return None
    if name.startswith("model.language_model."):
        name = "model." + name[len("model.language_model.") :]
    elif not name.startswith("model.") and name != "lm_head.weight":
        name = "model." + name
    layer_match = _LAYER_IDX_RE.match(name)
    if layer_match is not None and int(layer_match.group(1)) >= num_hidden_layers:
        return None
    if "rotary_emb.inv_freq" in name:
        return None
    if ".self_attn.indexer." in name and not keep_indexer:
        return None
    for src, dst in _CKPT_RENAMES:
        if name.endswith(src):
            return name[: -len(src)] + dst
    return name


def is_kda_layer(config: Any, layer_idx: int) -> bool:
    """Whether decoder layer `layer_idx` is a KDA linear-attention layer."""
    layer_types = config.layer_types
    return (
        layer_types is not None
        and layer_idx < len(layer_types)
        and layer_types[layer_idx] == "linear_attention"
    )


def kda_linear_attn_config(config: Any) -> dict[str, Any]:
    """The `linear_attn_config` dict the Kimi KDA layer reads.

    `Glm5NextTextConfig` keeps the KDA geometry as `linear_*` attributes; the
    raw dict survives only when the checkpoint ships one. Rebuilt from the
    attributes so both forms give the same layer.
    """
    raw = getattr(config, "linear_attn_config", None)
    kda_config = dict(raw) if isinstance(raw, dict) else {}
    kda_config.update(
        num_heads=int(config.linear_num_heads),
        head_dim=int(config.linear_head_dim),
        short_conv_kernel_size=int(config.linear_conv_kernel_dim),
        gate_lower_bound=getattr(config, "linear_lower_bound", -9.0),
        safe_gate=True,
    )
    return kda_config


class KdaLayerConfig:
    """The text config as the KDA layer sees it.

    Adds `linear_attn_config` (see `kda_linear_attn_config`) and forwards
    every other attribute, so the shared `hf_text_config` is never written.
    """

    def __init__(self, config: Any) -> None:
        self._config = config
        self.linear_attn_config = kda_linear_attn_config(config)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._config, name)


def _clamped_swiglu_fn(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _clamped_swiglu_jax(gate_up: jax.Array, *, limit: float) -> jax.Array:
    """JAX twin of `_clamped_swiglu_fn` (same op order and dtypes)."""
    gate, up = jnp.split(gate_up, 2, axis=-1)
    gate = jnp.minimum(gate, limit)
    up = jnp.clip(up, -limit, limit)
    # torch's bf16 silu computes in fp32 and rounds once.
    act = jax.nn.silu(gate.astype(jnp.float32)).astype(gate.dtype)
    return act * up


_SWIGLU_OPS: dict[float, Any] = {}


def get_clamped_swiglu_op(limit: float) -> Any:
    """Build (or fetch) the clamped SwiGLU op; call it at construction.

    Registering a `jax_op` cannot be traced, so the compiled backbone must
    find it cached.
    """
    op = _SWIGLU_OPS.get(limit)
    if op is None:
        op = pallas.jax_op(
            f"glm53::clamped_swiglu_l{limit:g}".replace(".", "p"),
            functools.partial(_clamped_swiglu_jax, limit=limit),
        )
        # The default fake rejects the symbolic token axis of the compiled
        # backbone's trace.
        op.register_fake(
            lambda gate_up: gate_up.new_empty(
                (*gate_up.shape[:-1], gate_up.shape[-1] // 2)
            )
        )
        _SWIGLU_OPS[limit] = op
    return op


def _clamped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """`silu(gate.clamp(max=L)) * up.clamp(-L, L)`; one `jax_op` on TPU."""
    if gate_up.device.type != "tpu":
        return _clamped_swiglu_fn(gate_up, limit)
    op = _SWIGLU_OPS.get(limit)
    if op is None:
        if torch.compiler.is_compiling():
            raise RuntimeError(
                f"glm53 clamped SwiGLU op for limit={limit} was not built "
                "before tracing; call get_clamped_swiglu_op at model "
                "construction."
            )
        op = get_clamped_swiglu_op(limit)
    return op(gate_up.contiguous())


# The TPU GMM kernel's clamped SwiGLU (`silu_and_mul_with_clamp`) hard-codes
# this limit; it equals the released GLM-5.3-Flash `swiglu_limit`.
_TPU_CLAMPED_SWIGLU_LIMIT = 10.0


def _enable_tpu_swiglu_clamp(experts: nn.Module, swiglu_limit: float) -> None:
    """Makes the TPU fused-MoE kernel apply GLM's clamped SwiGLU.

    The reference computes `silu(gate.clamp(max=L)) * up.clamp(-L, L)` in
    every expert. The TPU FP8 / unquantized MoE methods ignore `swiglu_limit`
    and resolve `silu` to the plain kernel activation, so this layer's method
    resolves it to the clamped kernel variant instead, as the MXFP4 method
    does. The string is resolved in `process_weights_after_loading`, after
    this is installed.
    """
    routed = getattr(experts, "routed_experts", experts)
    quant_method: Any = getattr(routed, "quant_method", None)
    resolve = getattr(quant_method, "_resolve_tpu_activation", None)
    if resolve is None:
        return  # Not a TPU MoE method.
    if abs(float(swiglu_limit) - _TPU_CLAMPED_SWIGLU_LIMIT) > 1e-6:
        raise NotImplementedError(
            f"GLM-5.3-Flash swiglu_limit={swiglu_limit} is not supported by the "
            f"TPU clamped SwiGLU kernel (limit={_TPU_CLAMPED_SWIGLU_LIMIT})."
        )

    def _resolve_clamped(layer: Any) -> str:
        activation = resolve(layer)
        if activation.lower() in ("silu", "silu_and_mul", "swiglu"):
            return "silu_and_mul_with_clamp"
        return activation

    quant_method._resolve_tpu_activation = _resolve_clamped


class Glm5NextMLP(nn.Module):
    """Clamped SwiGLU MLP used by the dense layers and the shared expert."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float = 10.0,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.swiglu_limit = float(swiglu_limit)
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        # Built now so the compiled backbone finds it cached.
        get_clamped_swiglu_op(self.swiglu_limit)

    def forward(self, x: torch.Tensor, out_row_chunks: int = 1) -> torch.Tensor:
        """`out_row_chunks`: ``down_proj`` per row chunk, for a row-chunked
        all-reduce of the output (`project_in_row_chunks`)."""
        gate_up, _ = self.gate_up_proj(x)
        activated = _clamped_swiglu(gate_up, self.swiglu_limit)
        return project_in_row_chunks(
            lambda rows: self.down_proj(rows)[0], activated, out_row_chunks
        )


class Glm5NextMoE(nn.Module):
    """GLM-5.3-Flash MoE block: routed experts, top-k, one shared expert.

    Routing matches the reference (`noaux_tc`): `sigmoid(logits) + bias` picks
    the top-k experts, the un-biased sigmoid scores of those experts are
    renormalized and multiplied by `routed_scaling_factor`. The shared expert
    is added unscaled. Routed experts are vLLM's `FusedMoE`, so the block-FP8
    checkpoint experts load through it, and its runner computes the routed
    and shared experts and reduces them across TP. The TPU MoE kernels apply
    GLM's clamped SwiGLU (see `_enable_tpu_swiglu_clamp`).
    """

    def __init__(
        self,
        config: Any,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        """reduce_results=False: the caller all-reduces the output where
        `output_is_partial` says it is TP-partial."""
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.swiglu_limit = float(config.swiglu_limit)

        # Registration order matters: `gate` and `shared_experts` are
        # registered before `experts` so `named_parameters()` reports them
        # under the checkpoint names (`mlp.gate.*`, `mlp.shared_experts.*`).
        self.gate = GateLinear(
            input_size=self.hidden_size,
            output_size=self.num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32),
            requires_grad=False,
        )

        n_shared = int(config.n_shared_experts or 0)
        self.shared_experts: Glm5NextMLP | None = None
        if n_shared > 0:
            self.shared_experts = Glm5NextMLP(
                hidden_size=self.hidden_size,
                intermediate_size=self.moe_intermediate_size * n_shared,
                swiglu_limit=self.swiglu_limit,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        self.experts = FusedMoEFactory(
            gate=self.gate,
            shared_experts=self.shared_experts,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            intermediate_size=self.moe_intermediate_size,
            renormalize=bool(config.norm_topk_prob),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=str(config.scoring_func),
            e_score_correction_bias=cast(
                torch.Tensor | None, self.gate.e_score_correction_bias
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            router_logits_dtype=torch.float32,
        )
        _enable_tpu_swiglu_clamp(self.experts, self.swiglu_limit)
        if not reduce_results:
            fused_moe_decode.defer_gmm_reduce(self.experts)

    def output_is_partial(self, hidden_states: torch.Tensor) -> bool:
        """Whether `forward(hidden_states)` is TP-partial: with
        reduce_results=False, the fused MoE op's GMM steps
        (`fused_moe_decode.defer_gmm_reduce`)."""
        return fused_moe_decode.gmm_output_is_partial(self.experts, hidden_states)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        is_2d = hidden_states.ndim == 2
        x_flat = hidden_states if is_2d else hidden_states.view(-1, self.hidden_size)
        router_logits, _ = self.gate(x_flat)
        # Routed + shared expert outputs, reduced across TP by the runner.
        out = self.experts(hidden_states=x_flat, router_logits=router_logits)
        return out if is_2d else out.view_as(hidden_states)


class Glm5NextMLAAttention(nn.Module):
    """NoPE multi-head latent attention (`dsa` sparse or `absorbed` dense).

    Under `"dsa"` (default when `index_topk` is present), `Glm53DsaIndexer`
    compresses 4-token pools into the `aux` owner, scores visible pools, and
    passes prefix-packed token rows into NoPE-only sparse MLA (`qk_rope_head_dim=0`).
    Under `"absorbed"`, `VllmTPUMLAAttention` caches the latent plus an all-zero
    rope pad and attends densely and causally.
    """

    def __init__(
        self,
        config: Any,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        vllm_config: VllmConfig | None = None,
        topk_buffer_rows: int | None = None,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = self.num_heads // self.tp_size
        self.q_lora_rank = int(config.q_lora_rank)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim or 0)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.v_head_dim)
        self.scaling = self.qk_head_dim**-0.5
        if self.qk_rope_head_dim != 0:
            raise NotImplementedError(
                "Glm5NextMLAAttention only supports NoPE MLA (qk_rope_head_dim=0)."
            )

        self.q_a_proj = ReplicatedLinear(
            self.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_a_proj",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.o_proj",
        )
        self.mla_impl = glm53_mla_impl(config)
        self.indexer: Glm53DsaIndexer | None = None
        # MTP IndexShare: draft steps 1+ reuse step 0's rows (set_skip_topk).
        self.skip_topk = False
        topk_buffer: torch.Tensor | None = None
        row_split = None
        if self.mla_impl == MLA_IMPL_DSA:
            if vllm_config is None:
                raise ValueError("The GLM-5.3 dsa MLA layer needs the vllm_config.")
            if envs.TPU_SPARSE_MLA_NOPE_ROW_SPLIT:
                row_split = dsa_row_mesh()
            local_rows = None
            if row_split is not None and topk_buffer_rows is None:
                # The row split reads only this rank's rows of those steps;
                # a shared top-k buffer (MTP) needs every row.
                shards = row_split[0].size
                local_rows = functools.partial(
                    sparse_mla_nope_row_split_applies, row_shards=shards
                )
            self.indexer = Glm53DsaIndexer(
                config,
                q_lora_rank=self.q_lora_rank,
                layout=glm53_dsa_layout_for_config(vllm_config, config),
                max_model_len=int(vllm_config.model_config.max_model_len),
                prefix=f"{prefix}.indexer",
                local_rows=local_rows,
            )
            if topk_buffer_rows is not None:
                topk_buffer = torch.full(
                    (topk_buffer_rows, self.indexer.topk_width),
                    -1,
                    dtype=torch.int32,
                )
        self.mla_rope_dim = glm53_mla_rope_dim(self.mla_impl)
        # Built now: the compiled forward finds it cached (`project_rows`).
        prebuild_uninitialized_rows_op()
        self.mla_attn = VllmTPUMLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.mla_rope_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            use_sparse=self.indexer is not None,
            topk_indices_buffer=topk_buffer,
            sparse_row_split=row_split,
        )

    def _select_tokens(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        in_row_chunks: int = 1,
    ) -> torch.Tensor | None:
        """The dsa indexer's `[T, topk_width]` token rows for this step.

        None only before the KV cache is bound (the memory-profile run), where
        the MLA op returns early without attending. Once bound, every step
        runs sparse attention: there is no dense fallback.
        """
        assert self.indexer is not None and self.mla_attn is not None
        num_tokens = q_lora.shape[0]
        buffer = self.mla_attn.topk_indices_buffer
        if self.skip_topk:
            assert buffer is not None, "skip_topk needs a top-k buffer"
            return buffer[:num_tokens]
        attn_metadata, _, kv_cache, _ = get_attention_context(self.mla_attn.layer_name)
        aux = getattr(self.mla_attn, "glm53_dsa_aux", None)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            return None
        if aux is None:
            raise RuntimeError(
                f"{self.prefix}: the dsa MLA cache is bound but its Index-K "
                "owner is missing; refusing to attend densely."
            )
        rows = self.indexer(
            hidden_states,
            q_lora,
            positions,
            aux,
            attn_metadata,
            in_row_chunks,
        )
        if buffer is not None:
            # Avoid slicing symbolic `rows[:buffer.shape[0]]` while tracing:
            # Dynamo simplifies `Min(s, cap)` by adding guard `s < cap`.
            rows_to_save = (
                rows[: buffer.shape[0]]
                if not torch.compiler.is_compiling() and rows.shape[0] > buffer.shape[0]
                else rows
            )
            updated = _TOPK_ROWS_UPDATE_OP(buffer, rows_to_save)
            buffer.copy_(updated)
        return rows

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out_row_chunks: int = 1,
        in_row_chunks: int = 1,
    ) -> torch.Tensor:
        """Attention output `[T, hidden]` (TP-partial with
        reduce_results=False), ``o_proj`` per row chunk for a row-chunked
        all-reduce of it (`project_in_row_chunks`), and the projections of
        the input per row chunk of an input that arrives in `in_row_chunks`
        chunks (a row-chunked reduce seam's), each beside the later chunks'
        reductions. The FP8 q_a / kv_a linears quantize the activation per
        row and accumulate in float32, so their chunks' values are the whole
        input's; the indexer's bf16 / float32 dots may round differently per
        chunk shape (`Glm53DsaIndexer.project`)."""
        q_lora = project_rows(
            lambda rows: self.q_a_layernorm(self.q_a_proj(rows)[0]),
            hidden_states,
            in_row_chunks,
        )
        kv_latent = project_rows(
            lambda rows: self.kv_a_layernorm(
                self.kv_a_proj_with_mqa(rows)[0][..., : self.kv_lora_rank]
            ),
            hidden_states,
            in_row_chunks,
        )
        q, _ = self.q_b_proj(q_lora)  # [T, H_local * qk_head_dim]

        q_nope = q.view(-1, self.num_local_heads, self.qk_nope_head_dim)
        q_pe = k_pe = None
        if self.mla_rope_dim:
            # zeros_like over an expanded view keeps the symbolic token dim
            # under torch.compile instead of passing a size tuple.
            q_pe = torch.zeros_like(q_nope[..., :1].expand(-1, -1, self.mla_rope_dim))
            k_pe = torch.zeros_like(
                kv_latent[:, None, :1].expand(-1, -1, self.mla_rope_dim)
            )
        topk_rows = None
        if self.indexer is not None:
            topk_rows = self._select_tokens(
                hidden_states, q_lora, positions, in_row_chunks
            )
        attn_out = self.mla_attn(
            (q_nope, q_pe), kv_latent, k_pe, topk_indices=topk_rows
        )
        return project_in_row_chunks(
            lambda rows: self.o_proj(rows)[0], attn_out, out_row_chunks
        )


class MhcDeferredPost(NamedTuple):
    """An mHC post (stream recombine) a layer owes, settled by the next pre."""

    sublayer_out: torch.Tensor  # [T, hidden_size]
    residual: torch.Tensor  # [T, hc_mult, hidden_size] bf16
    post: torch.Tensor  # [T, hc_mult, 1] f32
    comb: torch.Tensor  # [T, hc_mult, hc_mult] f32
    # sublayer_out is TP-partial: the seam all-reduces it first.
    partial: bool = False


# `post = 2 * sigmoid(...)` in the GLM-5.3 hyper-connection.
GLM53_HC_POST_MULT = 2.0


class Glm5NextHyperConnection(nn.Module):
    """One GLM-5.3 hyper-connection (mHC) site on the DeepSeek-V4 mHC kernels.

    GLM-5.3's mHC is DeepSeek-V4's (vLLM `mhc_pre_torch` / `mhc_post_torch`):
    an RMS-scaled mix GEMM, `sigmoid + eps` read gates, `2 * sigmoid` write
    gates and a softmax-initialized Sinkhorn with one eps for both the pre
    and the Sinkhorn, so it runs on the shared DeepSeek-V4 Pallas ops
    (`deepseek_v4_mhc_op`). GLM then applies a weighted RMSNorm
    (`sublayer_norm_weight`, the checkpoint's `input_layernorm` /
    `post_attention_layernorm`) to the collapsed stream, with the
    rounding points of vLLM's `rms_norm` op. The gated ops run all of it,
    the norm included, inside one kernel per site, on `fn` / `scale` /
    `base` prepared once in `process_weights_after_loading`. The residual
    streams are `[T, hc_mult, hidden_size]`; the parameters keep the
    checkpoint's names and shapes.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_mult: int,
        hc_sinkhorn_iters: int,
        hc_eps: float,
        rms_norm_eps: float,
        precedes_mla: bool = False,
        precedes_kda: bool = False,
        follows_mla: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        # Set when the sublayer after this site is the MLA (DSA) attention,
        # whose decode kernels take most of VMEM: the seam writes the streams
        # (read only by the next seam) to HBM itself, instead of XLA copying
        # them out of VMEM after it (`streams_in_hbm`). Bit-exact.
        self.precedes_mla = precedes_mla
        # Set before the KDA attention. The KDA and the MLA attention both
        # project their input per row chunk (`layer_in_row_chunks`): the
        # row-chunked reduce seam then returns the chunks' layer inputs
        # concatenated, not written into one buffer, so each chunk's
        # projection runs beside the later chunks' reductions.
        self.precedes_kda = precedes_kda
        # Set after the MLA (DSA) attention, whose output projection runs per
        # row chunk: the chunks' projections all run before the second
        # chunk's reduction, inside the wait on the first chunk's
        # (`parts_first`), instead of one per later chunk after its seam.
        self.follows_mla = follows_mla
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        self.rms_norm_eps = rms_norm_eps

        mix = (2 + hc_mult) * hc_mult
        self.fn = nn.Parameter(
            torch.empty((mix, hc_mult * hidden_size), dtype=torch.float32)
        )
        self.base = nn.Parameter(torch.empty(mix, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.sublayer_norm_weight = nn.Parameter(
            torch.ones(hidden_size, dtype=torch.float32)
        )
        # The gated kernels' layout of fn / scale / base; not checkpoint
        # entries, filled by `process_weights_after_loading`.
        self.register_buffer(
            "fn_stack",
            torch.empty((3 * mix, hc_mult * hidden_size), dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "gate_table",
            torch.empty(mhc_utils.GATE_TABLE_SHAPE, dtype=torch.float32),
            persistent=False,
        )
        self._weights_prepared = False

    def process_weights_after_loading(self) -> None:
        """Split `fn` into stacked bf16 chunks and pack `scale` / `base`, once."""
        # Imported here: the op module needs the model wrapper context.
        from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
            deepseek_v4_mhc_op,
        )

        prepared = deepseek_v4_mhc_op.prepare_mhc_weights(
            self.fn, self.scale, self.base
        )
        self.fn_stack, self.gate_table = prepared
        self._weights_prepared = True

    def _prepared_weights(self) -> tuple[torch.Tensor, ...]:
        if not self._weights_prepared:
            raise RuntimeError(
                "Glm5NextHyperConnection weights were never prepared; "
                "process_weights_after_loading did not run."
            )
        return (self.fn_stack, self.gate_table, self.sublayer_norm_weight)

    @property
    def mhc_ops(self) -> MHCGatedOps:
        """The DeepSeek-V4 mHC ops for this site's constants.

        Built outside the compiled region: the runner materializes every
        module's `mhc_ops` before the first compiled forward (see
        `deepseek_v4_mhc_op.get_mhc_ops`).
        """
        ops = self.__dict__.get("_mhc_ops_instance")
        if ops is None:
            # Imported here: the op module needs the model wrapper context.
            from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
                deepseek_v4_mhc_op,
            )

            ops = deepseek_v4_mhc_op.get_mhc_gated_ops(
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                GLM53_HC_POST_MULT,
                self.hc_sinkhorn_iters,
                self.rms_norm_eps,
                # Its all-reduce runs over the EP mesh.
                reduce_fused=ep_group_is_tp_group(),
                streams_in_hbm=self.precedes_mla,
                layer_in_chunks=self.precedes_kda or self.precedes_mla,
                reduce_parts_first=self.follows_mla,
            )
            object.__setattr__(self, "_mhc_ops_instance", ops)
        return ops

    def pre(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(post, comb, sublayer_input)` for the streams `residual`."""
        weights = self._prepared_weights()
        return self.mhc_ops.pre(residual, *weights)

    def start(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The chain start on the [T, hidden] embedding: `(residual, post,
        comb, sublayer_input)` with `residual` the embedding in every
        stream."""
        return self.mhc_ops.start(hidden_states, *self._prepared_weights())

    def post_pre(
        self,
        sublayer_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The previous sublayer's post fused with this site's pre.

        Returns `(residual, post, comb, sublayer_input)`, where `residual` is
        the streams after the previous sublayer's recombine.
        """
        weights = self._prepared_weights()
        return self.mhc_ops.fused(sublayer_out, residual, post, comb, *weights)

    def settle(
        self, deferred: MhcDeferredPost
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`post_pre` of a deferred post whose sublayer output may be
        TP-partial. Its all-reduce runs inside the seam op, in row chunks
        beside the seam (`reduce_fused`), in steps where it splits into
        chunks (`row_chunks`), else before the seam."""
        x, residual, post, comb = deferred[:4]
        if not deferred.partial:
            return self.post_pre(x, residual, post, comb)
        # The op splits by the same rule on the same rows; with 1 chunk it
        # would reduce, then run the seam, as below.
        if self.reduce_row_chunks(x) > 1:
            return self.mhc_ops.reduce_fused(
                x, residual, post, comb, *self._prepared_weights()
            )
        return self.post_pre(tensor_model_parallel_all_reduce(x), residual, post, comb)

    def layer_in_row_chunks(self, deferred: MhcDeferredPost | None) -> int:
        """How many row chunks `settle(deferred)` returns the layer input
        as, concatenated, for the sublayer to project per chunk; 1 when it
        is one buffer."""
        if deferred is None or not deferred.partial:
            return 1
        if not (self.precedes_kda or self.precedes_mla):
            return 1
        return self.reduce_row_chunks(deferred[0])

    def reduce_row_chunks(self, sublayer_out: torch.Tensor) -> int:
        """How many row chunks `settle` all-reduces a TP-partial [T, hidden]
        sublayer output in, inside the seam op; 1 when it all-reduces it
        whole, before the seam."""
        if (
            self.mhc_ops.reduce_fused is None
            or not shape_variants.can_branch_on_token_count()
        ):
            return 1
        return row_chunks(
            sublayer_out.shape[0], sublayer_out.shape[1] * sublayer_out.element_size()
        )


class Glm5NextDecoderLayer(nn.Module):
    """One decoder layer: mHC around (KDA | MLA) and (MLP | MoE)."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        layer_idx: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)

        hc_kwargs = dict(
            hidden_size=self.hidden_size,
            hc_mult=int(config.hc_mult),
            hc_sinkhorn_iters=int(config.hc_sinkhorn_iters),
            hc_eps=float(config.hc_eps),
            rms_norm_eps=float(config.rms_norm_eps),
        )
        # The layer's first seam fuses the previous layer's FFN post.
        self.attn_hc = Glm5NextHyperConnection(
            **hc_kwargs,
            precedes_mla=not is_kda_layer(config, layer_idx),
            precedes_kda=is_kda_layer(config, layer_idx),
        )
        self.ffn_hc = Glm5NextHyperConnection(
            **hc_kwargs, follows_mla=not is_kda_layer(config, layer_idx)
        )

        if is_kda_layer(config, layer_idx):
            self.self_attn: (
                glm53_kda_tpu.Glm53TpuKimiDeltaAttention | Glm5NextMLAAttention
            ) = glm53_kda_tpu.Glm53TpuKimiDeltaAttention(
                config=KdaLayerConfig(config),
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=False,
            )
        else:
            self.self_attn = Glm5NextMLAAttention(
                config=config,
                layer_idx=layer_idx,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                vllm_config=vllm_config,
                reduce_results=False,
            )

        # Every sublayer output is left TP-partial for the mHC seam after it
        # to all-reduce (`Glm5NextHyperConnection.settle`).
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp: nn.Module = Glm5NextMoE(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=False,
            )
        else:
            self.mlp = Glm5NextMLP(
                hidden_size=self.hidden_size,
                intermediate_size=int(config.intermediate_size),
                swiglu_limit=float(config.swiglu_limit),
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_streams: torch.Tensor | None,
        deferred: MhcDeferredPost | None = None,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, MhcDeferredPost]:
        """Runs the layer; returns `(hidden_streams, deferred_post)`.

        The FFN post is not applied here: it is returned as `deferred_post`
        and fused into the next layer's attention pre (or settled by the
        caller after the last layer), so the returned `hidden_streams` is
        stale. With a `deferred` post from the previous layer, the input
        `hidden_streams` is stale too and is not read. The backbone's first
        layer takes the [T, hidden] `embedding` instead, and builds the
        streams from it.
        """
        attn_hc, ffn_hc = self.attn_hc, self.ffn_hc
        in_row_chunks = attn_hc.layer_in_row_chunks(deferred)
        if embedding is not None and attn_hc.reduce_row_chunks(embedding) > 1:
            # A large step's chain start: the streams written flat by a
            # kernel (`MHCGatedOps.start`).
            residual, post, comb, norm_attn_in = attn_hc.start(embedding)
        elif deferred is None:
            # Chain start: a standalone pre, nothing to fuse it with.
            if embedding is not None:
                # [T, D] -> [T, M, D]: the same stream in every slot.
                hidden_streams = embedding.unsqueeze(-2).repeat(1, attn_hc.hc_mult, 1)
            assert hidden_streams is not None
            residual = hidden_streams
            post, comb, norm_attn_in = attn_hc.pre(residual)
        else:
            residual, post, comb, norm_attn_in = attn_hc.settle(deferred)
        # The output projections run in the row chunks the seam after them
        # reduces in (the next layer's attn_hc splits the same rows the same
        # way).
        out_row_chunks = ffn_hc.reduce_row_chunks(norm_attn_in)
        attn_out = self._run_attention(
            norm_attn_in, positions, out_row_chunks, in_row_chunks
        )
        residual, post, comb, norm_ffn_in = ffn_hc.settle(
            MhcDeferredPost(attn_out, residual, post, comb, partial=True)
        )
        if isinstance(self.mlp, Glm5NextMoE):
            ffn_out = self.mlp(norm_ffn_in)
        else:
            ffn_out = self.mlp(norm_ffn_in, out_row_chunks)
        partial = not isinstance(self.mlp, Glm5NextMoE) or self.mlp.output_is_partial(
            norm_ffn_in
        )
        return residual, MhcDeferredPost(ffn_out, residual, post, comb, partial)

    def _run_attention(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out_row_chunks: int,
        in_row_chunks: int = 1,
    ) -> torch.Tensor:
        if isinstance(self.self_attn, Glm5NextMLAAttention):
            return self.self_attn(
                hidden_states, positions, out_row_chunks, in_row_chunks
            )
        out = self.self_attn.forward_direct(
            hidden_states, positions, out_row_chunks, in_row_chunks
        )
        if out is not None:
            return out
        # The KDA layer's direct path declines eager steps without a state
        # cache (the startup profile run); run its generic forward instead.
        return self.self_attn(hidden_states=hidden_states, positions=positions)


# Without `--enforce-eager` the runner compiles the whole backbone once per
# token bucket (as for Kimi-K3 and DeepSeek-V4), replacing about a thousand
# eager dispatches per decode step with one TPU program. Under --enforce-eager
# the decorator sets `do_not_compile` and `__call__` runs `forward` directly.
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "intermediate_tensors": 0,
    }
)
class Glm5NextTextModel(nn.Module):
    """GLM-5.3-Flash backbone carrying the `hc_mult`-stream mHC residual."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.prefix = prefix or "model"
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.hidden_size = int(config.hidden_size)
        self.vocab_size = int(config.vocab_size)
        self.hc_mult = int(config.hc_mult)
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError(
                "GLM-5.3-Flash on TPU runs its hyper-connections on the bf16 "
                "DeepSeek-V4 mHC kernels; serve it with --dtype bfloat16."
            )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                self.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def _build_layer(prefix: str) -> Glm5NextDecoderLayer:
            return Glm5NextDecoderLayer(
                config=config,
                vllm_config=vllm_config,
                layer_idx=int(prefix.rsplit(".", 1)[1]),
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            int(config.num_hidden_layers),
            _build_layer,
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(self.hidden_size, eps=float(config.rms_norm_eps))
        else:
            self.norm = PPMissingLayer()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        del kwargs
        layers = self.layers[self.start_layer : self.end_layer]
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            # The first layer builds the hc_mult streams from it.
            embedding: torch.Tensor | None = hidden_states
            hidden_streams: torch.Tensor | None = None
        else:
            assert intermediate_tensors is not None
            embedding = None
            hidden_streams = cast(torch.Tensor, intermediate_tensors["hidden_streams"])

        deferred: MhcDeferredPost | None = None
        for layer in layers:
            hidden_streams, deferred = layer(
                positions=positions,
                hidden_streams=hidden_streams,
                deferred=deferred,
                embedding=embedding,
            )
            embedding = None
        if deferred is not None:
            # Settle the post the last layer deferred.
            ffn_hc = cast(Glm5NextDecoderLayer, self.layers[self.end_layer - 1]).ffn_hc
            sublayer_out = deferred.sublayer_out
            if (
                deferred.partial
                and get_pp_group().is_last_rank
                and ffn_hc.reduce_row_chunks(sublayer_out) > 1
            ):
                # The all-reduce in row chunks, each chunk's post and stream
                # mean beside the next chunk's reduction.
                assert isinstance(self.norm, RMSNorm)
                return self.norm(ffn_hc.mhc_ops.reduce_post_mean(*deferred[:4]))
            if deferred.partial:
                sublayer_out = tensor_model_parallel_all_reduce(sublayer_out)
            hidden_streams = ffn_hc.mhc_ops.post(
                sublayer_out, deferred.residual, deferred.post, deferred.comb
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_streams": hidden_streams})

        # Collapse the mHC streams by their mean, then the final RMSNorm.
        assert isinstance(self.norm, RMSNorm)
        return self.norm(hidden_streams.mean(dim=-2))


def load_glm53_checkpoint_tensor(
    module: nn.Module,
    name: str,
    ckpt_name: str,
    loaded_weight: torch.Tensor,
    params_dict: dict[str, nn.Parameter],
    loaded_params: set[str],
    unexpected: list[str],
) -> None:
    """Dispatch one normalized GLM-5.3 checkpoint tensor into `module`."""
    # 1. Per-expert routed weights -> FusedMoE `w13_*` / `w2_*`.
    expert_match = EXPERT_WEIGHT_RE.match(name)
    if expert_match is not None:
        param_kind, shard_id = EXPERT_SHARDS[expert_match.group("proj")]
        param_name = (
            f"{expert_match.group('prefix')}routed_experts."
            f"{param_kind}_{expert_match.group('suffix')}"
        )
        if is_pp_missing_parameter(param_name, module):
            return
        param = params_dict.get(param_name)
        if param is None:
            unexpected.append(ckpt_name)
            return
        cast(Any, param).weight_loader(
            param,
            loaded_weight,
            param_name,
            shard_id=shard_id,
            expert_id=int(expert_match.group("expert")),
        )
        loaded_params.add(param_name)
        return

    # 2. Unfused checkpoint shards -> fused vLLM parameters.
    for param_part, weight_part, shard_id in STACKED_PARAMS_MAPPING:
        if f"{weight_part}." not in name:
            continue
        candidate = name.replace(f"{weight_part}.", f"{param_part}.")
        if is_pp_missing_parameter(candidate, module):
            return
        param = params_dict.get(candidate)
        if param is None:
            continue
        cast(Any, param).weight_loader(param, loaded_weight, shard_id)
        loaded_params.add(candidate)
        return

    # 3. Everything else maps 1:1.
    remapped = maybe_remap_kv_scale_name(name, params_dict)
    if remapped is None:
        return
    name = remapped
    if is_pp_missing_parameter(name, module):
        return
    param = params_dict.get(name)
    if param is None:
        unexpected.append(ckpt_name)
        return
    loader = getattr(param, "weight_loader", default_weight_loader)
    loader(param, loaded_weight)
    loaded_params.add(name)


class Glm5NextForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsPP):
    """GLM-5.3-Flash text model on TPU.

    Also serves the released checkpoint's vision-language architecture
    (`Glm5NextForConditionalGeneration`, see the subclass) as text only.
    """

    packed_modules_mapping = PACKED_MODULES_MAPPING

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.config = self.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config

        self.model = Glm5NextTextModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                int(self.config.vocab_size),
                int(self.config.hidden_size),
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(int(self.config.vocab_size))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        hc_mult, hidden = int(self.config.hc_mult), int(self.config.hidden_size)
        return IntermediateTensors(
            {
                "hidden_streams": torch.zeros(
                    (batch_size, hc_mult, hidden), dtype=dtype, device=device
                )
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_model_all_reduce(self) -> Any:
        """`tpu_communicator.SupportsModelAllReduce`: the decode-sized TP
        all-reduces run on the Pallas all-reduce."""
        # Imported here: the model registry inspects this module off the TPU.
        from vllm_torchtpu.distributed.low_latency_all_reduce import (
            LowLatencyAllReduce,
        )

        return LowLatencyAllReduce()

    def process_weights_after_loading(self) -> None:
        """Post-load preparation that must happen before any traced forward.

        Folds every KDA layer's conv weight into the Kimi ops' layout, pads
        its fused in-projection to a lane multiple, and prepares every mHC
        site's weights (vLLM's per-module hook normally does this already;
        all are idempotent, and running them here keeps them independent of
        which hooks a vLLM version calls).
        """
        for module in self.modules():
            if isinstance(module, glm53_kda_tpu.Glm53TpuKimiDeltaAttention):
                module.fold_conv_weight()
                module.pad_in_proj_weight()
            elif isinstance(module, (Glm53DsaIndexer, Glm5NextHyperConnection)):
                module.process_weights_after_loading()

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        # Must match the KDA layer's `get_state_dtype`: the TPU platform sizes
        # the state cache from this classmethod, and vLLM allocates from the
        # layer.
        return glm53_kda_tpu.glm53_kda_state_dtype()

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        config = vllm_config.model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        num_heads = int(config.linear_num_heads)
        if num_heads % tp_size:
            raise ValueError(
                f"GLM-5.3-Flash KDA linear_num_heads={num_heads} is not "
                f"divisible by tensor_parallel_size={tp_size}."
            )
        # Must match the KDA layer's `get_state_shape`.
        return cast(
            Any,
            glm53_kda_tpu.glm53_kda_state_shape(
                int(config.linear_conv_kernel_dim),
                num_heads // tp_size,
                int(config.linear_head_dim),
            ),
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Loads `zai-org/GLM-5.3-Flash` weights.

        Handles the released checkpoint layout: `model.language_model.*`
        prefixes, per-expert block-FP8 routed experts
        (`mlp.experts.{e}.*_proj.weight` + `weight_scale_inv`), unfused KDA
        projections and short convolutions (packed into `in_proj_qkvgfab` /
        `conv1d`), and the mHC / sublayer norm tensors. The MTP layers, the
        vision tower and the sparse attention indexer are skipped.
        """
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        unexpected: list[str] = []
        num_layers = int(self.config.num_hidden_layers)
        keep_indexer = glm53_mla_impl(self.config) == MLA_IMPL_DSA

        for item in weights:
            ckpt_name, loaded_weight = item[:2]
            name = normalize_glm53_checkpoint_name(
                ckpt_name, num_layers, keep_indexer=keep_indexer
            )
            if name is None:
                continue
            load_glm53_checkpoint_tensor(
                self,
                name,
                ckpt_name,
                loaded_weight,
                params_dict,
                loaded_params,
                unexpected,
            )

        if unexpected:
            logger.warning(
                "GLM-5.3-Flash: %d checkpoint tensors had no matching parameter, "
                "e.g. %s",
                len(unexpected),
                unexpected[:20],
            )
        # The TPU block-FP8 linear method registers `weight_scale` as an alias
        # sharing storage with `weight_scale_inv`, so that load fills it.
        missing = sorted(
            n
            for n in params_dict
            if n not in loaded_params
            and not (n.endswith(".weight_scale") and f"{n}_inv" in loaded_params)
            and not is_pp_missing_parameter(n, self)
        )
        if missing:
            logger.warning(
                "GLM-5.3-Flash: %d parameters were not loaded from the "
                "checkpoint, e.g. %s",
                len(missing),
                missing[:40],
            )
        check_glm53_indexer_weights(missing, unexpected)
        return loaded_params


def check_glm53_indexer_weights(missing: list[str], unexpected: list[str]) -> None:
    """Refuse to serve "dsa" with indexer weights missing or unexpected."""
    bad_missing = [n for n in missing if ".indexer." in n]
    bad_unexpected = [n for n in unexpected if ".indexer." in n]
    if bad_missing or bad_unexpected:
        raise ValueError(
            "GLM-5.3 dsa indexer weights did not load cleanly: missing "
            f"{bad_missing[:10]}, unexpected {bad_unexpected[:10]}"
        )


class Glm5NextForConditionalGeneration(Glm5NextForCausalLM):
    """The released checkpoint's architecture, served as text only.

    The vision tower's weights are skipped at load.
    """
