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
"""The GLM-5.3-Flash kpool sparse-attention indexer module (``dsa``).

Parameter names match the checkpoint's ``self_attn.indexer.*`` tensors:
``wq_b``, ``wk``, ``weights_proj``, ``k_norm.{weight,bias}``,
``index_kpool_compress_gate`` and ``index_kpool_compress_ape``. The indexer is
replicated across tensor parallelism.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_torchtpu.glm53_dsa_pool_layout import Glm53DsaPoolLayout
from vllm_torchtpu.layers.adapter.custom_ops.glm53_dsa_indexer_op import (
    Glm53DsaIndexerSpec,
    build_glm53_dsa_indexer_op,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

INDEXER_LN_EPS = 1e-6
INDEXER_CHECKPOINT_TENSORS = (
    "wq_b.weight",
    "wk.weight",
    "weights_proj.weight",
    "k_norm.weight",
    "k_norm.bias",
    "index_kpool_compress_gate",
    "index_kpool_compress_ape",
)


class Glm53DsaIndexer(nn.Module):
    """Selects the tokens each query of a GLM-5.3 MLA layer attends to."""

    # Counts indexer launches (eager steps); read by tests and logs.
    calls: int = 0

    def __init__(
        self,
        config: Any,
        *,
        q_lora_rank: int,
        layout: Glm53DsaPoolLayout,
        max_model_len: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.n_heads = int(config.index_n_heads)
        self.head_dim = int(config.index_head_dim)
        self.kpool = int(config.index_kpool)
        topk_tokens = int(config.index_topk)
        if self.head_dim != 128 or self.n_heads != 32:
            raise NotImplementedError(
                "The GLM-5.3 dsa indexer expects 32 heads of dim 128, got "
                f"{self.n_heads} x {self.head_dim}."
            )
        if topk_tokens % self.kpool or self.kpool != layout.kpool:
            raise ValueError(
                f"index_topk={topk_tokens} / index_kpool={self.kpool} do not "
                f"match the dsa pool layout (kpool={layout.kpool})."
            )
        if not getattr(config, "index_kpool_always_select_tail", True):
            raise NotImplementedError(
                "The GLM-5.3 dsa indexer always appends the trailing pool."
            )
        self.wq_b = ReplicatedLinear(
            q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wq_b",
        )
        self.wk = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wk",
        )
        self.weights_proj = ReplicatedLinear(
            self.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=INDEXER_LN_EPS)
        self.k_norm.float()
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(self.head_dim, self.hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.kpool, self.head_dim, dtype=torch.float32),
            requires_grad=False,
        )
        self.spec = Glm53DsaIndexerSpec(
            layout=layout,
            num_heads=self.n_heads,
            head_dim=self.head_dim,
            topk_pools=topk_tokens // self.kpool,
            max_model_len=max_model_len,
            query_size=layout.num_speculative_tokens + 1,
        )
        self.indexer_op = build_glm53_dsa_indexer_op(prefix, self.spec)
        self._wp_fp32: torch.Tensor | None = None
        logger.info_once(
            "GLM-5.3 dsa sparse indexer built: top-%d pools of %d tokens, "
            "%d-wide token rows, query size %d.",
            self.spec.topk_pools,
            self.kpool,
            self.spec.topk_width,
            self.spec.query_size,
        )

    @property
    def topk_width(self) -> int:
        return self.spec.topk_width

    def _head_gate_weight(self) -> torch.Tensor:
        """``weights_proj`` as an fp32 ``[hidden, heads]`` matrix."""
        weight = cast(torch.Tensor, self.weights_proj.weight).float()
        if getattr(self.weights_proj, WEIGHT_FLIPPED_ATTR, False):
            return weight
        return weight.t()

    def process_weights_after_loading(self) -> None:
        """Cache the fp32 head-gate projection used every step."""
        self._wp_fp32 = self._head_gate_weight().contiguous()

    def project(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-token key, gate and fp32 head weights from the attention input."""
        k_raw, _ = self.wk(hidden_states)
        gate = F.linear(hidden_states, self.index_kpool_compress_gate)
        wp = self._wp_fp32 if self._wp_fp32 is not None else self._head_gate_weight()
        weights = torch.mm(hidden_states.float(), wp)
        k = F.layer_norm(
            k_raw.float(),
            (self.head_dim,),
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.eps,
        ).to(torch.bfloat16)
        return k, gate.to(torch.bfloat16), weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        aux: torch.Tensor,
        attn_metadata: Any,
    ) -> torch.Tensor:
        """Token rows ``[T, topk_width]`` for this step; updates ``aux``."""
        k, gate, weights = self.project(hidden_states)
        q, _ = self.wq_b(q_lora)
        q = q.view(-1, self.n_heads, self.head_dim)
        if not torch.compiler.is_compiling():
            # Dynamo cannot trace the logger; count and log outside tracing only.
            Glm53DsaIndexer.calls += 1
            logger.info_once(
                "GLM-5.3 dsa sparse indexing active: top-%d pools of %d tokens, "
                "%d-wide token rows.",
                self.spec.topk_pools,
                self.kpool,
                self.topk_width,
            )
        return self.indexer_op(
            aux,
            q,
            k,
            gate,
            weights,
            self.index_kpool_compress_ape,
            positions.to(torch.int32),
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
