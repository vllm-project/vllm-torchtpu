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
"""ERNIE 5.5 (``Ernie5_5_MoeForCausalLM``) on TPU.

Follows vLLM-ERNIE's ``Ernie5_5ForCausalLM`` (NVIDIA plugin)::

    X = expand(embed(ids))                          # [T, hc_mult, D] streams
    per layer: post, comb, x = hc_pre(X)
               X = post * Attn(attn_norm(x)) + comb^T X        # HCA or DSA
               post, comb, x = hc_pre(X)
               X = post * FFN(ffn_norm(x)) + comb^T X          # dense or MoE
    logits = multimax(lm_head(norm(hc_head(X))))   # fp32

HCA layers are DeepSeek-V4's compressed attention (``hca.py``), DSA layers
sparse MLA with a lightning indexer (``dsa.py``); mHC runs DeepSeek-V4's
Pallas ops, with each post deferred into the next pre. ERNIE's mHC RMS factor
is ``1 / (sqrt(mean) + eps)`` against DeepSeek-V4's ``rsqrt(mean + eps)``; at
``hc_eps = 1e-6`` the two differ by ~1e-6 relative.
"""

from __future__ import annotations

import sys
import typing
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import extract_layer_index, maybe_prefix

from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_mhc_op import (  # noqa: E501
    MHCOps,
    get_mhc_ops,
    get_mhc_post_op,
)
from vllm_torchtpu.models.vllm.deepseek_v4.layers import mhc_collapse_head
from vllm_torchtpu.models.vllm.deepseek_v4.model import _HostStagedParams

from . import variants  # noqa: F401  (the supported variants)
from .config import CAPTURE_KEY
from .dsa import Ernie55DSAAttention
from .hca import Ernie55HCAAttention
from .loading import ROWS, Fp8Dequantizer, checkpoint_to_param, load_rows
from .moe import Ernie55MoE, ernie55_mlp

# Rank of the VHA head-mixing factors (`vha_postmix_U/V` are `[heads, 16]`).
VHA_RANK = 16
HC_POST_MULT = 2.0


def _fp32_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


class Ernie55DecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        layer_idx = extract_layer_index(prefix)
        self.attn: nn.Module
        if config.is_dsa_layer(layer_idx):
            self.attn = Ernie55DSAAttention(vllm_config, f"{prefix}.attn", VHA_RANK)
        else:
            self.attn = Ernie55HCAAttention(vllm_config, f"{prefix}.attn", VHA_RANK)
        self.ffn: nn.Module
        if layer_idx < config.first_k_dense_replace:
            self.ffn = ernie55_mlp(
                config,
                config.intermediate_size,
                vllm_config.quant_config,
                prefix=f"{prefix}.ffn",
            )
        else:
            self.ffn = Ernie55MoE(vllm_config, prefix=f"{prefix}.ffn")
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        mix = (2 + config.hc_mult) * config.hc_mult
        width = config.hc_mult * config.hidden_size
        self.hc_attn_fn = _fp32_param(mix, width)
        self.hc_attn_base = _fp32_param(mix)
        self.hc_attn_scale = _fp32_param(3)
        self.hc_ffn_fn = _fp32_param(mix, width)
        self.hc_ffn_base = _fp32_param(mix)
        self.hc_ffn_scale = _fp32_param(3)

    @property
    def mhc_ops(self) -> MHCOps:
        """This layer's mHC Pallas ops, built once outside the trace (the TPU
        runner reads this property before the first compiled forward)."""
        ops = self.__dict__.get("_mhc_ops_instance")
        if ops is None:
            ops = get_mhc_ops(
                self.config.rms_norm_eps,
                self.config.hc_eps,
                self.config.hc_eps,
                HC_POST_MULT,
                self.config.hc_sinkhorn_iters,
            )
            object.__setattr__(self, "_mhc_ops_instance", ops)
        return ops

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``x`` is the previous sublayer's output and ``(residual, post_mix,
        res_mix)`` the post it still owes, settled here by the fused op; the
        first layer gets the streams and no state."""
        ops = self.mhc_ops
        if residual is None:
            residual = x
            post_mix, res_mix, x = ops.pre(
                x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
            )
        else:
            residual, post_mix, res_mix, x = ops.fused(
                x,
                residual,
                post_mix,
                res_mix,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
            )
        x = self.attn(positions, self.attn_norm(x))
        residual, post_mix, res_mix, x = ops.fused(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
        )
        x = self.ffn(self.ffn_norm(x))
        return x, residual, post_mix, res_mix


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class Ernie55Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        # The compile wrapper keys the on-disk compile cache on self.prefix.
        self.prefix = prefix
        config = vllm_config.model_config.hf_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.layers = nn.ModuleList(
            [
                Ernie55DecoderLayer(vllm_config, prefix=f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        hc_dim = config.hc_mult * config.hidden_size
        self.hc_head_fn = _fp32_param(config.hc_mult, hc_dim)
        self.hc_head_base = _fp32_param(config.hc_mult)
        self.hc_head_scale = _fp32_param(1)

    @property
    def mhc_post_op(self):
        """The op that settles the post the last layer deferred."""
        op = self.__dict__.get("_mhc_post_op_instance")
        if op is None:
            op = get_mhc_post_op()
            object.__setattr__(self, "_mhc_post_op_instance", op)
        return op

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise NotImplementedError("ERNIE 5.5 on TPU has no pipeline parallelism")
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        x = inputs_embeds.unsqueeze(-2).repeat(1, self.config.hc_mult, 1)
        residual = post_mix = res_mix = None
        for layer in self.layers:
            x, residual, post_mix, res_mix = layer(
                x, positions, post_mix, res_mix, residual
            )
        x = self.mhc_post_op(x, residual, post_mix, res_mix)
        x = mhc_collapse_head(
            x,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.config.rms_norm_eps,
            self.config.hc_eps,
        )
        return self.norm(x)


def multimax(
    logits: torch.Tensor, ranges: torch.Tensor, ts: torch.Tensor
) -> torch.Tensor:
    """ERNIE's learned logit transform (fp32), in the reference's op order."""
    r, t = ranges.float(), ts.float()
    return (
        logits
        + t[0] * (r[0] - logits).relu()
        + t[1] * (logits - r[1]).relu()
        + t[2] * (r[2] - logits).relu().square()
        + t[3] * (logits - r[3]).relu().square()
    )


class Ernie5_5_MoeForCausalLM(nn.Module):
    """ERNIE 5.5 hybrid HCA/DSA mHC decoder for TPU."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        # 43 layers of mHC + attention trace deeper than CPython's default
        # frame limit during AOT capture.
        sys.setrecursionlimit(50000)
        config = vllm_config.model_config.hf_config
        if get_pp_group().world_size > 1:
            raise NotImplementedError("ERNIE 5.5 on TPU has no pipeline parallelism")
        if config.multimax != "lm_head":
            raise NotImplementedError(
                f"ERNIE 5.5 on TPU implements multimax='lm_head'; got "
                f"{config.multimax!r}"
            )
        self.config = config
        quant_config = vllm_config.quant_config
        weight_block_size = getattr(quant_config, "weight_block_size", None)
        self.fp8_block_size: tuple[int, int] | None = (
            tuple(weight_block_size) if weight_block_size else None
        )
        self.model = Ernie55Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.multimax_ranges = _fp32_param(4)
        self.multimax_ts = _fp32_param(4)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        capture = vllm_config.additional_config.get(CAPTURE_KEY)
        if capture is not None:
            # Parity tooling, loaded only on request.
            from .validation import capture as capture_hooks

            capture_hooks.install(self, capture)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return multimax(logits.float(), self.multimax_ranges, self.multimax_ts)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        import safetensors.torch  # pyrefly: ignore

        # Keep the experts' e8m0 scale bytes raw; a float8_e8m0fnu copy into
        # the uint8 parameter would convert their values.
        safetensors.torch._TYPES["F8_E8M0"] = torch.uint8
        params = dict(self.named_parameters())
        expert_mapping = self.get_expert_mapping()
        dequantize = Fp8Dequantizer(params, self.fp8_block_size)
        staged = _HostStagedParams()
        loaded: set[str] = set()
        try:
            for name, weight, shard_id in dequantize(self._mapped(weights)):
                if ".experts." in name:
                    loaded |= self._load_expert(
                        name, weight, params, expert_mapping, staged
                    )
                    continue
                param = staged.stage(name, params[name])
                loader = typing.cast(
                    Callable[..., None],
                    getattr(param, "weight_loader", default_weight_loader),
                )
                if shard_id is None:
                    loader(param, weight)
                elif isinstance(shard_id, tuple) and shard_id[0] == ROWS:
                    load_rows(param, weight, shard_id[1])
                else:
                    loader(param, weight, shard_id)
                loaded.add(name)
        finally:
            staged.flush_all()
        dequantize.check_drained()
        return loaded

    def _mapped(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor, Any]]:
        """Checkpoint tensors under parameter names, ``(name, tensor, shard)``.

        Drops what TPU does not serve: the bundled DSpark draft (``model.mtp``)
        and the FlashIndexer gates.
        """
        num_layers = self.config.num_hidden_layers
        for ckpt_name, weight in weights:
            mapped = checkpoint_to_param(ckpt_name, num_layers)
            if mapped is None:
                continue
            name, shard_id, transform = mapped
            if transform is not None:
                weight = transform(weight)
            yield name, weight, shard_id

    @staticmethod
    def _load_expert(
        name: str,
        weight: torch.Tensor,
        params: dict[str, nn.Parameter],
        expert_mapping: list[tuple[str, str, int, str]],
        staged: _HostStagedParams,
    ) -> set[str]:
        if name.endswith(".weight_scale_inv"):
            name = name.removesuffix("_inv")
        if weight.dtype in (torch.int8, torch.float8_e8m0fnu):
            # Packed FP4 pairs and e8m0 exponents, as raw bytes.
            weight = weight.view(torch.uint8)
        for param_name, weight_name, expert_id, shard_id in expert_mapping:
            if weight_name not in name:
                continue
            mapped = name.replace(weight_name, param_name)
            if mapped not in params:
                experts = mapped.split(".experts.")[0] + ".experts."
                raise KeyError(
                    f"Expert tensor {name} maps to {mapped}, which is not a "
                    "parameter; the layer's expert parameters are "
                    f"{sorted(n for n in params if n.startswith(experts))}"
                )
            param = staged.stage(mapped, params[mapped])
            loader = typing.cast(Callable[..., bool], param.weight_loader)
            # Experts of other EP ranks report failure.
            if loader(
                param,
                weight,
                mapped,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            ):
                return {mapped}
            return set()
        raise ValueError(f"Expert tensor {name} matches no expert parameter")
