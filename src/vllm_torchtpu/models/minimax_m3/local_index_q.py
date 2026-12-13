# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: every rank computes the index queries of all
lanes.

The split index scoring (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS) scores part ``lane``
of a rank's pages for
every index head, so it needs the index query of every lane. By default a Pallas group
exchange gathers them
over the TP group before the scoring (one barrier round and one copy round, ~4-5 us per
layer at c32 whatever
the size). Here qkv_proj also carries the other lanes' index_q columns, appended after
index_k: its e4m3
weight becomes ``[K, N + (lanes - 1) * D]``, gathered once after loading (`prepare`).
The decoder's input
rows and their split-e4m3 terms are the same on every TP rank, so each of those columns
comes out of the same
GEMM with the same bits as on its owner (a column's result does not depend on the other
columns: checked on
TPU for the c32 decode forms, levers/megakernel/c32a/dcpx). The qk norm + rope kernel
norms and rotates them
with the index_q row (`qk_norm_rope(extra_index_heads=...)`), the same per-head steps as
the owner's index head.

TP rank r = lane * dcp + member holds index head r // replicas = its lane when the KV-
head replicas equal
the DCP size (one KV head per DCP group): the lanes are the index heads.
"""

import torch
from torch import nn
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

MARK_ATTR = "_minimax_m3_local_index_q"
PREPARED_ATTR = "_minimax_m3_local_index_q_prepared"


def refusals() -> list[str]:
    """Env combinations whose qkv_proj readers would take the widened weight as
    their own."""
    out = []
    if envs.TPU_MINIMAX_M3_MK_BACKBONE:
        out.append("TPU_MINIMAX_M3_MK_BACKBONE reads qkv_proj's weight")
    if envs.TPU_MINIMAX_M3_FUSED_RESIDUAL_AR:
        out.append("TPU_MINIMAX_M3_FUSED_RESIDUAL_AR reads qkv_proj's weight")
    if (
        envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS
        and "qkvn" in envs.TPU_MINIMAX_M3_MEGA_MOE_OPTS.split("+")
    ):
        out.append("TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn folds qkv_proj's weight")
    return out


def mark(attn: nn.Module, fp4: bool, tp_size: int) -> int:
    """From the attention's __init__: mark qkv_proj for `prepare` when the flag applies
    to this layer.
    Returns the number of extra index heads (lanes - 1), 0 when off."""
    if not (
        envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q
        and envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS
    ):
        return 0
    dcp = attn.dcp_size
    if not (
        fp4
        and dcp > 1
        and attn.num_kv_heads == 1
        and attn.kv_head_replicas == dcp
        and tp_size % dcp == 0
    ):
        raise NotImplementedError(
            "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q needs the split scoring's "
            "layout: 4-bit caches, one KV head per DCP group (dcp "
            f"{dcp}, kv heads per rank {attn.num_kv_heads}, "
            f"replicas {attn.kv_head_replicas})"
        )
    if bad := refusals():
        raise NotImplementedError(
            "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: " + "; ".join(bad)
        )
    lanes = tp_size // dcp
    attn.qkv_proj.__dict__[MARK_ATTR] = (
        lanes,
        dcp,
        attn.head_dim,
        (attn.num_heads + 2) * attn.head_dim,
    )
    return lanes - 1


def other_lanes(lane: int, lanes: int) -> list[int]:
    """The lanes whose index heads this rank appends, in order."""
    return [j for j in range(lanes) if j != lane]


def _all_gather_cpu(t: torch.Tensor) -> torch.Tensor:
    tp = get_tp_group()
    local = t.cpu().contiguous()
    seen = [torch.empty_like(local) for _ in range(tp.world_size)]
    torch.distributed.all_gather(seen, local, group=tp.cpu_group)
    return torch.stack(seen)


def extend(
    w: torch.Tensor,
    scale: torch.Tensor,
    gathered_w: torch.Tensor,
    gathered_s: torch.Tensor,
    rank: int,
    lanes: int,
    dcp: int,
    d: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[w | other lanes' index_q columns]`` and their scales. gathered_w [tp, K, d] /
    gathered_s [tp, d]:
    every rank's index_q columns; lane j's are member 0's (both members hold
    the same head)."""
    cols = [gathered_w[j * dcp] for j in other_lanes(rank // dcp, lanes)]
    scales = [gathered_s[j * dcp] for j in other_lanes(rank // dcp, lanes)]
    return torch.cat([w, *(c.to(w.device) for c in cols)], dim=1), torch.cat(
        [scale, *(s.to(scale.device, scale.dtype) for s in scales)]
    )


def prepare(layer: nn.Module) -> None:
    """After loading, on the e4m3 [K, N] per-channel weight (collective over TP, CPU
    group): append the other
    lanes' index_q columns and scales."""
    lanes, dcp, d, off = layer.__dict__[MARK_ATTR]
    w, s = layer.weight.data, layer.weight_scale.data
    if w.dtype != torch.float8_e4m3fn or w.dim() != 2:
        raise NotImplementedError(
            "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: qkv_proj weight "
            f"{w.dtype} {tuple(w.shape)}"
        )
    mine = w[:, off : off + d].cpu().contiguous()
    # gloo carries no 8-bit float: send the bytes as int32.
    gw = _all_gather_cpu(mine.view(torch.int32)).view(torch.float8_e4m3fn)
    gs = _all_gather_cpu(s[off : off + d].float())
    rank = get_tp_group().rank_in_group
    w2, s2 = extend(w, s, gw, gs, rank, lanes, dcp, d)
    from vllm.model_executor.utils import replace_parameter

    replace_parameter(layer, "weight", nn.Parameter(w2, requires_grad=False))
    replace_parameter(layer, "weight_scale", nn.Parameter(s2, requires_grad=False))
    layer.__dict__[PREPARED_ATTR] = lanes - 1
    logger.info_once(
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q=1: qkv_proj %s -> %s (+%d index heads)",
        tuple(w.shape),
        tuple(w2.shape),
        lanes - 1,
    )


def extra_heads(qkv_proj: nn.Module) -> int:
    """Extra index heads qkv_proj's output carries (0 unless prepared)."""
    return qkv_proj.__dict__.get(PREPARED_ATTR, 0)


def lane_heads(
    index_q: torch.Tensor, extra: torch.Tensor, lane: torch.Tensor, lanes: int
) -> torch.Tensor:
    """``[T, lanes, D]`` index queries in lane order from this rank's ``index_q [T, D]``
    and the others'
    ``extra [T, (lanes - 1) * D]`` (in `other_lanes` order). `lane` (int tensor, one
    element) is this rank's
    lane: lane j < lane sits at extra block j, lane j > lane at block j - 1."""
    t, d = index_q.shape
    ex = extra.view(t, lanes - 1, d)
    # pad: [own, ex_0, ..., ex_{L-2}]; lane j reads index 1 + j - (j > lane), or 0 when
    # j == lane.
    allh = torch.cat([index_q.unsqueeze(1), ex], dim=1)
    j = torch.arange(lanes, device=index_q.device, dtype=torch.int32)
    ln = lane.reshape(()).to(torch.int32)
    src = torch.where(j == ln, torch.zeros_like(j), 1 + j - (j > ln).to(torch.int32))
    return allh.index_select(1, src)
