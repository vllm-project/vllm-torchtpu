# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: every rank computes the index
queries of all lanes.

The split index scoring (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS) scores part
``lane`` of a rank's pages for every index head, so it needs the index query of
every lane. By default a Pallas group exchange gathers them over the TP group
before the scoring (one barrier round and one copy round, ~4-5 us per layer at
c32 whatever the size).

Here qkv_proj gets a small companion linear, ``qkv_proj.iq_ext``: the e4m3
``[K, (lanes - 1) * D]`` index_q columns of the other lanes and their
per-channel scales, gathered once after loading (`prepare`). The served path
contracts the decoder's input rows with it by the same quant method and form
as qkv_proj (same rows, same split-e4m3 terms on every TP rank), so each column
has its owner's bits: a column's result does not depend on the GEMM's other
columns as long as it sits in a whole 256-lane tile, in the split-e4m3 forms
(TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS buckets; TPU check at N = 512 / 1536 / 1920,
levers/megakernel/c32a/dcpx: a column of a half tile, or any column of the bf16
"widen" form above those rows, may round differently). So the companion is
padded to whole tiles, and only steps in the split rows take it (`applies`);
larger steps keep the group exchange. qkv_proj's own weight is unchanged, so the MKB
paths (which read it and its output's width) are untouched. The qk norm + rope
kernel norms and rotates the extra heads with the index_q row
(`qk_norm_rope(extra=...)`), the same per-head steps as the owner's index head.

TP rank r = lane * dcp + member holds index head r // replicas = its lane when
the KV-head replicas equal the DCP size (one KV head per DCP group): the lanes
are the index heads.
"""

import torch
from torch import nn
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

MARK_ATTR = "_minimax_m3_local_index_q"
EXT = "iq_ext"
# The companion's width is padded to whole MXU lane tiles (see the module doc).
TILE = 256


# Kernel A's row cap (mega_moe.MAX_TOKENS = min(TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS, kernel.MAX_ROWS)).
MEGA_MOE_ROW_CAP = 48


def split_rows(num_tokens) -> bool:
    """Whether a step of `num_tokens` rows is in the index-split rows
    (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN..MAX_TOKENS), the only steps whose
    attention reads the companion's lanes (ops/msa.py's split branch)."""
    hi = envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS
    return bool(hi) and max(1, envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS) <= num_tokens <= hi


def qkvn_overlap(mega_max: int, opts, split_min: int, split_max: int) -> tuple | None:
    """The step sizes (lo, hi) where Kernel A's qkvn (T <= mega_max, capped at
    MEGA_MOE_ROW_CAP, with "qkvn" in `opts`) hands the next layer's attention a
    computed qkv AND the step is in the index-split rows
    (max(1, split_min)..split_max; split_max 0: unbounded): the companion
    would have no input rows. None: no such step."""
    m_hi = min(int(mega_max or 0), MEGA_MOE_ROW_CAP)
    if m_hi <= 0 or "qkvn" not in set(opts):
        return None
    # split_max 0 (the split off: LOCAL_Q never marks a layer then): no upper bound, the old any-T refusal
    lo, hi = max(1, int(split_min or 0)), min(int(split_max), m_hi) if split_max else m_hi
    return (lo, hi) if lo <= hi else None


def refusals() -> list[str]:
    """Env combinations that hand the attention a computed qkv without the
    input rows the companion linear contracts, on a step that takes the
    split branch. Kernel A's qkvn only on steps of T <= MEGA_MOE_MAX_TOKENS:
    refused only when such a T is also in the index-split rows (e.g. c16
    INDEX_SPLIT_MIN_TOKENS=16 with MEGA_MOE_MAX_TOKENS=8 is accepted; the
    attention then touches the companion on the qkvn steps, `touch`)."""
    out = []
    if envs.TPU_MINIMAX_M3_FUSED_RESIDUAL_AR:
        out.append("TPU_MINIMAX_M3_FUSED_RESIDUAL_AR passes qkv without its rows")
    both = qkvn_overlap(envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS, envs.TPU_MINIMAX_M3_MEGA_MOE_OPTS.split("+"),
                        envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS, envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS)
    if both is not None:
        out.append(f"TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn passes qkv without its rows (T {both[0]}..{both[1]} take both "
                   "Kernel A qkvn and the index split)")
    return out


def mark(attn: nn.Module, fp4: bool, tp_size: int) -> int:
    """From the attention's __init__: mark qkv_proj for `prepare` when the flag
    applies to this layer. Returns the number of extra index heads (lanes - 1),
    0 when off."""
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
    off = (attn.num_heads + 2) * attn.head_dim
    attn.qkv_proj.__dict__[MARK_ATTR] = (lanes, dcp, attn.head_dim, off)
    return lanes - 1


def other_lanes(lane: int, lanes: int) -> list[int]:
    """The lanes whose index heads this rank's companion linear holds, in
    order."""
    return [j for j in range(lanes) if j != lane]


def _all_gather_cpu(t: torch.Tensor) -> torch.Tensor:
    tp = get_tp_group()
    local = t.cpu().contiguous()
    seen = [torch.empty_like(local) for _ in range(tp.world_size)]
    torch.distributed.all_gather(seen, local, group=tp.cpu_group)
    return torch.stack(seen)


def ext_columns(
    gathered_w: torch.Tensor,
    gathered_s: torch.Tensor,
    rank: int,
    lanes: int,
    dcp: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The other lanes' index_q columns ``[K, (lanes - 1) * D]`` and scales.
    gathered_w [tp, K, D] / gathered_s [tp, D]: every rank's index_q columns;
    lane j's are member 0's (both members hold the same head)."""
    src = [j * dcp for j in other_lanes(rank // dcp, lanes)]
    w = torch.cat([gathered_w[r] for r in src], dim=1)
    s = torch.cat([gathered_s[r] for r in src])
    return w, s


class ExtLinear(nn.Module):
    """qkv_proj's companion: the other lanes' index_q columns, run by
    qkv_proj's quant method with qkv_proj's prefix and kernel plans (so every
    bucket takes qkv_proj's form)."""

    def __init__(
        self, qkv_proj: nn.Module, w: torch.Tensor, s: torch.Tensor, heads: int
    ):
        super().__init__()
        self.weight = nn.Parameter(w, requires_grad=False)
        self.weight_scale = nn.Parameter(s, requires_grad=False)
        # Real heads; the columns past them are zero padding.
        self.heads = heads
        self.prefix = getattr(qkv_proj, "prefix", "")
        for k, v in qkv_proj.__dict__.items():
            # The flipped-layout marker and quant's kernel plans (_PLAN_ATTR,
            # _WIDEN_ATTR): plain attributes, not modules or tensors.
            ours = k.startswith(("_minimax_m3_", "_tpu_")) and k != MARK_ATTR
            if ours and isinstance(v, (bool, str, tuple)):
                self.__dict__[k] = v


def prepare(layer: nn.Module) -> None:
    """After loading and quant's plans, on the e4m3 [K, N] per-channel qkv
    weight (collective over TP, CPU group): attach ``layer.iq_ext``."""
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
    ew, es = pad_tiles(*ext_columns(gw, gs, rank, lanes, dcp))
    ext = ExtLinear(layer, ew.to(w.device), es.to(s.device, s.dtype), lanes - 1)
    layer.add_module(EXT, ext)
    logger.info_once(
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q=1: qkv_proj %s + iq_ext %s "
        "(%d index heads of the other lanes)",
        tuple(w.shape),
        tuple(ew.shape),
        lanes - 1,
    )


def pad_tiles(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w [K, n] / s [n] padded to whole `TILE`-lane tiles: zero columns, scale 1."""
    n = w.shape[1]
    pad = -n % TILE
    if not pad:
        return w, s
    zw = torch.zeros(w.shape[0], pad, dtype=torch.float32).to(w.dtype)
    return torch.cat([w, zw], dim=1), torch.cat([s, s.new_ones(pad)])


def applies(hidden_states) -> bool:
    """Whether this step's rows take the companion: plain bf16 rows in the
    split-e4m3 buckets of qkv_proj (outside the W8A8 rows). Static per trace:
    the same split as quant.apply's own form choice."""
    if (
        not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dtype != torch.bfloat16
    ):
        return False
    rows = hidden_states.shape[0]
    w8a8 = (
        max(1, envs.TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS)
        <= rows
        <= envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS
    )
    split = (
        max(1, envs.TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS)
        <= rows
        <= envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS
    )
    return split and not w8a8


def touch(ext: nn.Module) -> torch.Tensor:
    """An int32 zero [1] that reads the companion's weight and scale (in
    quant.apply's order), for steps that do not take it: every trace keeps the
    same inputs in the same order (shape_variants' bucket hand-over)."""
    w = ext.weight[:1, :1].reshape(1).view(torch.uint8).to(torch.int32)
    s = ext.weight_scale[:1].to(torch.int32)
    return (w + s) * 0


def ext_linear(qkv_proj: nn.Module) -> nn.Module | None:
    """The companion linear once `prepare` ran, else None."""
    return qkv_proj._modules.get(EXT)


def lane_heads(
    index_q: torch.Tensor, extra: torch.Tensor, lane: torch.Tensor, lanes: int
) -> torch.Tensor:
    """``[T, lanes, D]`` index queries in lane order from this rank's
    ``index_q [T, D]`` and the others' ``extra [T, (lanes - 1) * D]`` (in
    `other_lanes` order). `lane` (int tensor, one element) is this rank's
    lane: lane j < lane sits at extra block j, lane j > lane at block j - 1."""
    t, d = index_q.shape
    ex = extra.view(t, lanes - 1, d)
    # [own, ex_0, ..., ex_{L-2}]: lane j reads 0 when j == lane, else
    # 1 + j - (j > lane).
    allh = torch.cat([index_q.unsqueeze(1), ex], dim=1)
    j = torch.arange(lanes, device=index_q.device, dtype=torch.int32)
    ln = lane.reshape(()).to(torch.int32)
    src = torch.where(j == ln, torch.zeros_like(j), 1 + j - (j > ln).to(torch.int32))
    return allh.index_select(1, src)
