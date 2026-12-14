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
"""Qwen4Exp (Qwen3.8 Flash Next) text model for TPU.

Follows the layer structure of upstream vllm/models/qwen4_exp/nvidia/model.py;
upstream enables Qwen4Exp only on CUDA and ROCm. Hyper-connections use the
upstream torch implementation in qwen4_exp.common; the sublayers reuse GDN
linear attention alongside dedicated TPU attention/QSA, n-gram PLE, and
tokamax routing-MoE blocks with optional ``--enable-hc-sp`` sequence
parallelism.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, ClassVar, cast

import torch
from torch import _check as torch_check
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsKVCacheGrouping,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    maybe_prefix,
)
from vllm.models.qwen4_exp.common.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import (
    create_kv_cache_group_specs,
    is_kv_cache_spec_uniform,
)
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_groups as default_get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu.additional_config_flags import (
    ATTN_BATCHED_RPA_KEY,
    additional_config_bool,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.distributed.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
    tp_rank_buffer,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.moe import Qwen4ExpSparseMoeBlock
from vllm_torchtpu.models.qwen4_exp.layers.ple import (
    PLEStateCache,
    Qwen4ExpPLELayer,
    Qwen4ExpPLETable,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from transformers import Qwen3NextConfig, Qwen4ExpTextConfig
    from vllm.config import VllmConfig


def hc_config(vllm_config: VllmConfig) -> HyperConnectionConfig:
    """HyperConnectionConfig shared by target layers and the MTP head."""
    config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
    # Qwen4Exp checkpoints store one hc_norm weight per element of the
    # hc_count * hidden_size stream, normalized per stream.
    return HyperConnectionConfig(
        hc_count=config.hc_count,
        hidden_size=config.hidden_size,
        params_dtype=torch.get_default_dtype(),
        hc_lowrank=config.hc_lowrank,
        rms_norm_eps=config.rms_norm_eps,
        hc_per_branch_norm=True,
    )


def drop_unused_indexer_mapper(module: nn.Module) -> WeightsMapper:
    """Skips QSA indexer weights when no Qwen4ExpAttention builds an indexer."""
    if any(
        isinstance(sub, Qwen4ExpAttention) and sub.indexer is not None
        for sub in module.modules()
    ):
        return WeightsMapper()
    return WeightsMapper(orig_to_new_substr={".self_attn.indexer.": None})


class Qwen4ExpDecoderLayer(nn.Module):
    """Attention and MoE sublayers, each wrapped by a gated hyper-connection.

    The residual is hc_count * hidden_size wide; hc_norm replaces the usual
    input and post-attention norms.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        *,
        layer_type: str | None = None,
        enable_ple: bool = True,
        input_is_sharded: bool | None = None,
    ) -> None:
        super().__init__()
        config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
        layer_index = extract_layer_index(prefix)
        if layer_type is None:
            layer_types = config.layer_types
            assert layer_types is not None
            layer_type = layer_types[layer_index]
        self.layer_type = layer_type
        self.sequence_parallel = vllm_config.parallel_config.enable_hc_sp
        self.input_is_sharded = (
            self.sequence_parallel if input_is_sharded is None else input_is_sharded
        )

        # The Qwen3-Next layers read only fields the Qwen4Exp text config also
        # has; the transformers class just does not subclass Qwen3NextConfig.
        layer_config = cast("Qwen3NextConfig", config)
        if self.layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                layer_config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.sequence_parallel,
            )
        elif self.layer_type == "indexed_attention":
            # The checkpoint's full_attention (QSA) layers; see config.py.
            self.self_attn = Qwen4ExpAttention(
                config,
                model_config=vllm_config.model_config,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=not self.sequence_parallel,
                attn_batched_rpa=additional_config_bool(
                    vllm_config, ATTN_BATCHED_RPA_KEY
                ),
            )
        else:
            raise ValueError(f"Unsupported Qwen4Exp layer type {self.layer_type!r}")

        # ple_layer_ids is one-indexed; each PLE layer's hash layout follows
        # its rank among them. Its state shares this layer's GDN state spec
        # (config.py admits PLE only on GDN layers).
        ple_layer_ids = config.ple_layer_ids or []
        if enable_ple and layer_index + 1 in ple_layer_ids:
            self.ple: Qwen4ExpPLELayer | None = Qwen4ExpPLELayer(
                config,
                sorted(set(ple_layer_ids)).index(layer_index + 1),
                vllm_config.quant_config,
                prefix=f"{prefix}.ple",
            )
            self.ple_cache: PLEStateCache | None = PLEStateCache(
                prefix=f"{prefix}.ple",
                vllm_config=vllm_config,
                state_spec_layer=self.linear_attn,
                window_shape=(
                    self.ple.conv_state_len,
                    config.hidden_size * config.hc_count,
                ),
                window_dtype=self.ple.conv1d.weight.dtype,
                context_len=self.ple.ple_embedding.ngram_size - 1,
                eos_token_id=self.ple.ple_embedding.eos_token_id,
            )
        else:
            self.ple = None
            self.ple_cache = None
        if self.input_is_sharded and not self.sequence_parallel:
            raise ValueError("input_is_sharded requires sequence_parallel.")
        if self.sequence_parallel and not self.input_is_sharded and self.ple is None:
            raise ValueError(
                "Unsharded sequence-parallel input is only supported on PLE layers."
            )
        self.tp_rank: torch.Tensor | None
        self.register_buffer(
            "tp_rank",
            tp_rank_buffer()
            if self.ple is not None and self.sequence_parallel
            else None,
            persistent=False,
        )

        self.mlp = Qwen4ExpSparseMoeBlock(
            vllm_config,
            prefix=f"{prefix}.mlp",
            sequence_parallel=self.sequence_parallel,
        )
        hc = hc_config(vllm_config)
        self.attn_hyper_connection = GatedResidual(hc)
        self.mlp_hyper_connection = GatedResidual(hc)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = positions.shape[-1]

        # Step 1: Optional PLE layer.
        if (ple_layer := self.ple) is not None:
            assert self.ple_cache is not None
            if input_ids is None:
                raise ValueError("Qwen4Exp n-gram PLE needs the input token ids.")
            if self.input_is_sharded:
                hidden_states = sp_all_gather(hidden_states, num_tokens=num_tokens)

            ple_inputs, prev_windows = self.ple_cache.read(hidden_states, input_ids)
            ple_out = ple_layer(hidden_states, ple_inputs, prev_windows)
            self.ple_cache.write(ple_inputs, prev_windows, ple_out)
            hidden_states = hidden_states + ple_out.output

        # Step 2.1: HC for attention layer.
        block_input, residuals = self.attn_hyper_connection.mix(hidden_states)
        if self.sequence_parallel:
            # On PLE layers, hidden_states is already replicated, so
            # block_input spans all tokens and only residuals are sharded.
            if self.ple is not None:
                assert self.tp_rank is not None
                hyper_input, hyper_input_normed = residuals
                residuals = (
                    sp_shard(hyper_input, tp_rank=self.tp_rank),
                    sp_shard(hyper_input_normed, tp_rank=self.tp_rank),
                )
            else:
                block_input = sp_all_gather(block_input, num_tokens=num_tokens)

        # Step 2.2: Attention layer.
        if self.layer_type == "linear_attention":
            block_output = self.linear_attn(hidden_states=block_input)
        else:
            block_output = self.self_attn(
                positions=positions, hidden_states=block_input
            )
        if self.sequence_parallel:
            block_output = sp_reduce_scatter(block_output)

        # Step 2.3: HC and attention combine layer.
        hidden_states = self.attn_hyper_connection.combine(block_output, residuals)

        # Step 3.1: HC for MLP layer.
        block_input, residuals = self.mlp_hyper_connection.mix(hidden_states)
        # Step 3.2: MLP layer.
        block_output = self.mlp(block_input, num_valid_tokens=num_valid_tokens)
        # Step 3.3: HC and MLP combine layer.
        return self.mlp_hyper_connection.combine(block_output, residuals)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module):
    """Hyper-connected Qwen4Exp text backbone without the LM head."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
        self.hc_count = config.hc_count
        self.sequence_parallel = vllm_config.parallel_config.enable_hc_sp
        # PLE requires replicated tokens, which embed_tokens already outputs, so
        # inputs_embeds stays replicated when layer 0 has PLE (1-indexed) to
        # avoid an immediate all-gather in layer 0.
        ple_layer_ids = config.ple_layer_ids or ()
        self.shard_input_embeds = self.sequence_parallel and 1 not in ple_layer_ids
        self.tp_rank: torch.Tensor | None
        self.register_buffer(
            "tp_rank",
            tp_rank_buffer() if self.shard_input_embeds else None,
            persistent=False,
        )
        spec_config = vllm_config.speculative_config
        self._serves_mtp = spec_config is not None and spec_config.method == "mtp"
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        layers = [
            Qwen4ExpDecoderLayer(
                vllm_config,
                prefix=f"{prefix}.layers.{idx}",
                input_is_sharded=self.sequence_parallel
                and (idx > 0 or self.shard_input_embeds),
            )
            for idx in range(config.num_hidden_layers)
        ]
        self.layers = nn.ModuleList(layers)
        # Every indexed_attention layer sees the step's query_start_loc, so
        # the first one supplies the real token count.
        self._count_layer_idx = next(
            (
                idx
                for idx, layer in enumerate(layers)
                if layer.layer_type == "indexed_attention"
            ),
            None,
        )
        # Reduces the hc_count streams to the single stream fed to lm_head.
        # It only mixes, so it has no block_inject_weight.
        self.hyper_connection_mixer = GatedResidual(
            hc_config(vllm_config), use_combine=False
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _num_valid_tokens(self) -> torch.Tensor | None:
        if self._count_layer_idx is None:
            return None
        layer = cast("Qwen4ExpDecoderLayer", self.layers[self._count_layer_idx])
        return layer.self_attn.num_valid_tokens()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.sequence_parallel:
            # Unify inputs_embeds.shape[0] and positions.shape[-1] in ShapeEnv
            # so sharded lengths match later narrows to positions.shape[-1].
            torch_check(
                inputs_embeds.shape[0] == positions.shape[-1],
                lambda: "inputs_embeds and positions token counts must match.",
            )
        if self.shard_input_embeds:
            assert self.tp_rank is not None
            inputs_embeds = sp_shard(inputs_embeds, tp_rank=self.tp_rank)
        hidden_states = inputs_embeds.repeat(1, self.hc_count)
        num_valid_tokens = self._num_valid_tokens()
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, input_ids, num_valid_tokens)
        mixed, _ = self.hyper_connection_mixer.mix(hidden_states)
        if self.sequence_parallel:
            mixed = sp_all_gather(mixed, num_tokens=positions.shape[-1])
        if self._serves_mtp:
            # The MTP draft starts from the streams before the mix (mtp.py).
            # They go out as the one aux hidden state, which Eagle3Proposer
            # hands to an MTP draft in place of the mixed state.
            return mixed, [hidden_states]
        return mixed


def _uses_default_kv_grouping(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> bool:
    """Whether vLLM's default KV grouping should handle ``kv_cache_spec``."""
    if not kv_cache_spec or (
        vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
    ):
        return True
    return (
        any(isinstance(spec, HiddenStateCacheSpec) for spec in kv_cache_spec.values())
        or len({spec.page_size_bytes for spec in kv_cache_spec.values()}) != 1
        or is_kv_cache_spec_uniform(kv_cache_spec)
        or UniformTypeKVCacheSpecs.from_specs(kv_cache_spec) is not None
    )


def _best_hybrid_group_size(
    vllm_config: VllmConfig,
    buckets: dict[KVCacheSpec, list[str]],
) -> int:
    """Returns the candidate group size minimizing per-request layer-blocks.

    vLLM's default hybrid planner picks ``max_layers`` whenever
    ``max_layers < 1.5 * min_layers``, ignoring which bucket grows with
    sequence length. On Qwen4Exp at K=3 (37 Mamba + 26 FullAttention), that
    pads the O(seq_len) FullAttention group to 37 layers instead of keeping it
    unpadded at 26 layers and splitting O(1) Mamba into two groups.

    Each FullAttention bucket stays unsplit (``group_size >= len(layers)``) so
    layers sharing a spec (such as QSA's main and index caches) stay on one
    block table. Distinct FullAttention specs with equal padded page size land
    in separate groups, which ``_check_qsa_caches_share_a_group`` rejects for a
    QSA layer's main and index caches. Watchpoint: if PLEStateCache ever stops
    sharing GDN's MambaSpec (for example via ``tp_replicated=True``), PLE
    becomes a 1-layer bucket.
    """
    bucket_costs = [
        (
            len(layers),
            cdiv(spec.max_memory_usage_bytes(vllm_config), spec.page_size_bytes),
        )
        for spec, layers in buckets.items()
    ]
    min_attn_group_size = max(
        (
            len(layers)
            for spec, layers in buckets.items()
            if isinstance(spec, FullAttentionSpec)
        ),
        default=1,
    )
    # Break ties toward larger group sizes (fewer groups).
    candidates = sorted(
        {count for count, _ in bucket_costs if count >= min_attn_group_size},
        reverse=True,
    )

    def per_request_layer_blocks(group_size: int) -> int:
        return group_size * sum(
            cdiv(count, group_size) * blocks for count, blocks in bucket_costs
        )

    return min(candidates, key=per_request_layer_blocks)


def _check_qsa_caches_share_a_group(groups: list[KVCacheGroupSpec]) -> None:
    """Rejects groups that separate a QSA layer's main and index caches.

    ``Qwen4ExpQSA`` addresses its index cache through the main cache's block
    table, so both caches of a layer must sit in one KV cache group.
    """
    group_of = {
        name: idx for idx, group in enumerate(groups) for name in group.layer_names
    }
    for name, idx in group_of.items():
        if not name.endswith(".index_cache"):
            continue
        main_name = name.removesuffix(".index_cache") + ".attn"
        main_idx = group_of.get(main_name)
        if main_idx is not None and main_idx != idx:
            raise ValueError(
                f"QSA index cache {name} and main cache {main_name} are in "
                "different KV cache groups, but Qwen4ExpQSA addresses both "
                "through the main cache's block table."
            )


def get_qwen4_exp_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    """Cost-based hybrid KV grouping shared by Qwen4Exp text and VL models."""
    if _uses_default_kv_grouping(vllm_config, kv_cache_spec):
        return default_get_kv_cache_groups(vllm_config, kv_cache_spec)
    buckets: dict[KVCacheSpec, list[str]] = defaultdict(list)
    for layer_name, spec in kv_cache_spec.items():
        buckets[spec].append(layer_name)
    best_size = _best_hybrid_group_size(vllm_config, buckets)
    grouped_layers: list[list[str]] = []
    for layers in buckets.values():
        num_groups = cdiv(len(layers), best_size)
        grouped_layers.extend(layers[idx::num_groups] for idx in range(num_groups))
    # Mirror upstream _get_kv_cache_groups_uniform_page_size 1.5x rule for logging only.
    min_layers = min(len(layers) for layers in buckets.values())
    max_layers = max(len(layers) for layers in buckets.values())
    default_size = max_layers if max_layers < min_layers * 1.5 else min_layers
    if best_size != default_size:
        init_logger(__name__).info_once(
            "Qwen4Exp cost-based hybrid KV grouping selected group_size=%d "
            "(default=%d, group_sizes=%s).",
            best_size,
            default_size,
            tuple(len(layers) for layers in grouped_layers),
        )
    groups = create_kv_cache_group_specs(kv_cache_spec, grouped_layers)
    _check_qsa_caches_share_a_group(groups)
    return groups


class Qwen4ExpForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsKVCacheGrouping):
    """Text-only Qwen4Exp on TPU, also used for the vision-language arch."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    # Qwen3.5's mapping fuses the split GDN, attention and shared-expert
    # projections that Qwen4Exp checkpoints use as well.
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={
            # PLE hash statistics, which upstream skips as well.
            "hashstats_": None,
            "token_lookup": None,
        },
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "mtp.": None,
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if intermediate_tensors is not None:
            raise NotImplementedError("Qwen4Exp on TPU does not support PP")
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
        spec_config = vllm_config.speculative_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            num_spec=spec_config.num_speculative_tokens if spec_config else 0,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        return get_qwen4_exp_kv_cache_groups(vllm_config, kv_cache_spec)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | drop_unused_indexer_mapper(self)
        if not any(isinstance(module, Qwen4ExpPLELayer) for module in self.modules()):
            # The checkpoint keeps its PLE weights when ple_layer_ids is
            # overridden to [].
            mapper = mapper | WeightsMapper(orig_to_new_substr={".ple.": None})
        loaded = AutoWeightsLoader(self).load_weights(weights, mapper=mapper)
        for module in self.modules():
            if isinstance(module, Qwen4ExpPLETable):
                module.finalize_weights()
        return loaded
