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
"""Local-first MoE entry of a "full" SP step (TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY).

The MoE of an SP step waits for the e4m3 all-gather of every rank's rows
(~44 MB per rank at 8K tokens), then routes and runs the shared expert on the
gathered rows. Both only need each row, not the gathered block:

- "router": the router and top-k run on this rank's own rows (the e4m3 rows
  it sends, dequantized as the gathered rows are) while the rows are in
  flight; the top-k ids and weights are all-gathered (8 bytes per slot) and
  the routed experts take them instead of routing the gathered rows.
- "shared": the shared expert runs on this rank's own rows with every rank's
  shard of its weights (gathered once at load), and its output is added to
  the reduce-scattered routed output. The full weights replace the shard as
  [TP, ...] blocks, this rank's first, with the per-channel scales likewise,
  so every other path reads block 0 of the same parameters
  (compilation/shape_variants.py hands buckets between traces only then).
"""

import jax
import jax.numpy as jnp
import torch
from torch import nn
from torch_tpu._internal import pallas
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_o_proj

logger = init_logger(__name__)

# Set on the shared expert's linears that prepare() replicates, and once done.
PREPARE_ATTR = "_minimax_m3_moe_local_full"
PREPARED_ATTR = "_minimax_m3_moe_local_full_prepared"

_ALL = frozenset(("router", "shared"))


def parts() -> frozenset[str]:
    """The parts TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY moves before the gather.
    "shared" is dropped where a path reads the shared expert's weight in its
    vLLM layout (TP-dense decode experts, the mega MoE kernel)."""
    value = envs.TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY or "off"
    if value in ("off", "0"):
        return frozenset()
    chosen = _ALL if value in ("1", "all") else frozenset((value,))
    if "shared" in chosen and (
        envs.TPU_MOE_TP_DENSE_FP4_MAX_TOKENS or envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS
    ):
        chosen = chosen - {"shared"}
    return chosen


def mark(shared_experts: nn.Module) -> None:
    """Marks the shared expert's linears for prepare() when "shared" is on."""
    if "shared" in parts():
        setattr(shared_experts.gate_up_proj, PREPARE_ATTR, True)
        setattr(shared_experts.down_proj, PREPARE_ATTR, True)


def _rank() -> int:
    return sp_o_proj.get_tp_group().rank_in_group


def prepare(layer: nn.Module) -> None:
    """After loading (collective over TP, through the host like sp_o_proj):
    the e4m3 [K, N] shard and its per-channel scale [N] become every rank's,
    [TP, K, N] and [TP, N], block j rank (rank + j) % TP's. Weights and scales
    are unchanged, so block 0 is the old shard bit for bit."""
    if not (
        layer.weight.dtype == torch.float8_e4m3fn
        and getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        and layer.weight.dim() == 2
        and layer.weight_scale.dim() == 1
    ):
        logger.warning(
            "TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY: %s is not an e4m3 [K, N] weight "
            "with a per-channel scale; its shared expert stays TP-sharded.",
            getattr(layer, "prefix", "?"),
        )
        return
    device = layer.weight.device
    rank = _rank()
    # gloo carries no 8-bit float: send the bytes as int32.
    w = layer.weight.data.cpu().contiguous()
    blocks = sp_o_proj._all_gather_cpu(w.view(torch.int32)).view(torch.float8_e4m3fn)
    scale = layer.weight_scale.data
    scales = sp_o_proj._all_gather_cpu(scale.float()).to(scale.dtype)
    blocks = torch.roll(blocks, -rank, dims=0).contiguous()
    scales = torch.roll(scales, -rank, dims=0).contiguous()
    replace_parameter(
        layer, "weight", nn.Parameter(blocks.to(device), requires_grad=False)
    )
    replace_parameter(
        layer, "weight_scale", nn.Parameter(scales.to(device), requires_grad=False)
    )
    setattr(layer, PREPARED_ATTR, True)
    logger.info_once(
        "TPU_MINIMAX_M3_SP_MOE_LOCAL_ENTRY: shared expert weights replicated "
        "(e.g. %s -> %s, +%d bytes per linear per rank)",
        tuple(w.shape),
        tuple(blocks.shape),
        (blocks.numel() - w.numel()) * blocks.element_size()
        + (scales.numel() - scale.numel()) * scales.element_size(),
    )


def prepared(shared_experts: nn.Module) -> bool:
    return bool(
        getattr(shared_experts.gate_up_proj, PREPARED_ATTR, False)
        and getattr(shared_experts.down_proj, PREPARED_ATTR, False)
    )


def local_scale(layer: nn.Module) -> torch.Tensor:
    """This rank's per-channel scale [N] (block 0 of a prepared linear's)."""
    s = layer.weight_scale
    return s if s.dim() == 1 else s[0]


def _gate_up_all(
    q: jax.Array, row_scale: jax.Array, w: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """e4m3 rows [T, K] (f32 row scales [T, 1]) x every rank's e4m3 gate_up
    block [TP, K, N] (scales [TP, N]): bf16 [T, TP, N], each block as
    quant._e4m3_rows_matmul computes it."""
    acc = jax.lax.dot_general(
        q, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    out = acc * row_scale[:, :, None] * w_scale.astype(jnp.float32)[None]
    return out.astype(jnp.bfloat16)


def _down_all(act: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
    """bf16 [T, TP, I] x every rank's e4m3 down block [TP, I, N] with its
    per-channel power-of-two scale [TP, N]: the scaled weight is exact in
    bf16, so this is the sum of the ranks' partials, f32 [T, N]."""
    wb = (w.astype(jnp.float32) * w_scale.astype(jnp.float32)[:, None, :]).astype(
        jnp.bfloat16
    )
    return jax.lax.dot_general(
        act, wb, (((1, 2), (0, 1)), ((), ())), preferred_element_type=jnp.float32
    )


_gate_up_op = pallas.jax_op("pallas::minimax_m3_moe_local_shared_gate_up", _gate_up_all)
_gate_up_op.register_fake(
    lambda q, rs, w, ws: q.new_empty(
        (q.shape[0], w.shape[0], w.shape[2]), dtype=torch.bfloat16
    )
)
_down_op = pallas.jax_op("pallas::minimax_m3_moe_local_shared_down", _down_all)
_down_op.register_fake(
    lambda act, w, ws: act.new_empty((act.shape[0], w.shape[2]), dtype=torch.float32)
)


def shared_local(
    shared_experts: nn.Module, q: torch.Tensor, row_scale: torch.Tensor
) -> torch.Tensor:
    """The shared expert's full output (f32 [T, hidden]) for this rank's own
    e4m3 rows, from the prepared (replicated) weights."""
    gate_up = shared_experts.gate_up_proj
    down = shared_experts.down_proj
    gu = _gate_up_op(q, row_scale, gate_up.weight, gate_up.weight_scale)
    rows, tp, width = gu.shape
    act = shared_experts.act_fn(gu.reshape(rows * tp, width))
    act = act.reshape(rows, tp, act.shape[-1])
    return _down_op(act, down.weight, down.weight_scale)
