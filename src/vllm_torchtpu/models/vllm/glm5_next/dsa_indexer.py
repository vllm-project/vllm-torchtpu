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
``index_kpool_compress_gate`` and ``index_kpool_compress_ape``. The indexer
weights and its Index-K pool writes are replicated across tensor parallelism;
when the TP group is the whole world, each TP rank scores and selects a slice
of the rows and the slices are all-gathered, except on the steps the MLA row
split serves, where each rank keeps its own rows (``local_rows``).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from jax.sharding import Mesh
from torch import nn
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_torchtpu.distributed.ep_mesh import _ep_mesh_order
from vllm_torchtpu.distributed.row_chunked_all_reduce import (
    project_rows_into_one_buffer,
)
from vllm_torchtpu.glm53_dsa_pool_layout import Glm53DsaPoolLayout
from vllm_torchtpu.layers.adapter.custom_ops.glm53_dsa_indexer_op import (
    Glm53DsaIndexerSpec,
    build_glm53_dsa_indexer_op,
)
from vllm_torchtpu.layers.adapter.custom_ops.uninitialized_op import (
    prebuild_uninitialized_rows_op,
    uninitialized_rows,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def project_rows(
    project: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, chunks: int
) -> torch.Tensor:
    """`project(x)` for a row-wise `project`, per row chunk of an `x` that
    arrives in `chunks` chunks (a row-chunked reduce seam's layer input),
    written into one buffer, uninitialized on TPU
    (`project_rows_into_one_buffer`)."""
    new_rows = uninitialized_rows if x.device.type == "tpu" else None
    return project_rows_into_one_buffer(project, x, chunks, new_rows)


INDEXER_LN_EPS = 1e-6
_ROW_AXIS = "glm53_dsa_rows"


def tp_world_mesh(axis_name: str) -> Mesh | None:
    """A one-axis mesh over the TP group when it is the whole world (torch_tpu
    meshes span the world, numbering positions by torch rank); None otherwise.
    """
    if not dist.is_initialized():
        return None
    return _tp_world_mesh(axis_name)


@cache
def _tp_world_mesh(axis_name: str) -> Mesh | None:
    tp = get_tp_group()
    if tp.world_size <= 1:
        return None
    if tuple(int(r) for r in tp.ranks) != tuple(range(dist.get_world_size())):
        logger.info_once(
            "TP ranks %s are not the whole world: no TP mesh for %s.",
            tuple(tp.ranks),
            axis_name,
        )
        return None
    from torch.tpu.pallas import get_pallas_mesh

    return get_pallas_mesh(axis_names=(axis_name,))


def tp_row_mesh(axis_name: str) -> tuple[Mesh, int] | None:
    """The TP world mesh in the device order of ``build_ep_mesh``, and this
    rank's position on it; None when there is no TP world mesh.

    torch_tpu compiles every Pallas kernel of a module under one
    DeviceAssignment, so the indexer's ``shard_map`` takes the EP mesh's order
    (``_ep_mesh_order``): beside the fused MoE decode kernel's EP mesh, a
    torch-rank-ordered mesh fails to compile.
    """
    if not dist.is_initialized():
        return None
    return _tp_row_mesh(axis_name)


def dsa_row_mesh() -> tuple[Mesh, int] | None:
    """The mesh the indexer splits its rows over (``tp_row_mesh``), and this
    rank's position on it; the MLA layer's row split uses the same one."""
    return tp_row_mesh(_ROW_AXIS)


@cache
def _tp_row_mesh(axis_name: str) -> tuple[Mesh, int] | None:
    ranked = _tp_world_mesh(axis_name)
    if ranked is None:
        return None
    devices = list(ranked.devices.flat)  # position r holds torch rank r
    order = _ep_mesh_order(tuple(int(d.id) for d in devices))
    mesh = Mesh(np.asarray([devices[r] for r in order]), axis_names=(axis_name,))
    return mesh, order.index(dist.get_rank())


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
        local_rows: Callable[[int], bool] | None = None,
    ) -> None:
        """``local_rows``: the step sizes whose rows only this rank's MLA row
        split reads (``build_glm53_dsa_indexer_op``)."""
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
        row = dsa_row_mesh()
        row_mesh = None if row is None else row[0]
        self.indexer_op = build_glm53_dsa_indexer_op(
            prefix, self.spec, row_mesh=row_mesh, local_rows=local_rows
        )
        # This rank's mesh position as data, so every rank runs one program.
        self.row_index: torch.Tensor | None
        self.register_buffer(
            "row_index",
            None if row is None else torch.tensor([row[1]], dtype=torch.int32),
            persistent=False,
        )
        self._wp_fp32: torch.Tensor | None = None
        # Built now: the compiled forward finds it cached (`project`).
        prebuild_uninitialized_rows_op()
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
        self, hidden_states: torch.Tensor, in_row_chunks: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-token key, gate and fp32 head weights from the attention input,
        per row chunk of an input that arrives in `in_row_chunks` chunks
        (`project_rows_into_one_buffer`). Split by rows, XLA may tile these
        bf16 / float32 dots differently, so a few values can round
        differently from the whole input's (about 1e-4 of the keys by an ulp
        at 8192 rows on tpu7x)."""
        wp = self._wp_fp32 if self._wp_fp32 is not None else self._head_gate_weight()

        def key(rows: torch.Tensor) -> torch.Tensor:
            k_raw, _ = self.wk(rows)
            return F.layer_norm(
                k_raw.float(),
                (self.head_dim,),
                self.k_norm.weight,
                self.k_norm.bias,
                self.k_norm.eps,
            ).to(torch.bfloat16)

        def gate(rows: torch.Tensor) -> torch.Tensor:
            return F.linear(rows, self.index_kpool_compress_gate).to(torch.bfloat16)

        def weights(rows: torch.Tensor) -> torch.Tensor:
            return torch.mm(rows.float(), wp)

        return tuple(  # type: ignore[return-value]
            project_rows(f, hidden_states, in_row_chunks) for f in (key, gate, weights)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        aux: torch.Tensor,
        attn_metadata: Any,
        in_row_chunks: int = 1,
    ) -> torch.Tensor:
        """Token rows ``[T, topk_width]`` for this step; updates ``aux``.
        `in_row_chunks`: as `project`'s."""
        k, gate, weights = self.project(hidden_states, in_row_chunks)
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
            self.row_index,
        )
