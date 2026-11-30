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
"""Per-rank Qwen3.8 segment-kernel operands from loaded vLLM `qwen4_exp` modules.

Segment `s` covers QSA layer `q = att_every*s + att_every-1` after its
attention core, then the linear-attention layers up to the next QSA layer
(none for the last segment). Kernel layer `j = 0` is `q`; `j >= 1` is
`q + j`. Dense weights stay BF16 (no requantization); routed experts are the
vLLM per-channel FP8 tensors, passed zero-copy. Every operand is this rank's
local shard of the kernel's `P('tp')` input, in `plan.w_names` order.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from vllm_torchtpu.layers.adapter.quantization.unquantized import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.megakernel import planner
from vllm_torchtpu.megakernel.blocks.gdn import GDNBlock
from vllm_torchtpu.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.models.qwen38 import Qwen38Geometry
from vllm_torchtpu.megakernel.ops import FP8, rup
from vllm_torchtpu.megakernel.spec import ModelSpec

from .weight_collector import pack_expert_views_layer

FP8_E4M3_MAX = 448.0

try:
    from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
except Exception:  # pragma: no cover - CPU unit-test stubs without adapter
    KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"


def quantize_fp8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., K, N]` to FP8 E4M3 with per-column (`N`) float32 scales `[..., N]`."""
    wf = w.float()
    amax = wf.abs().amax(dim=-2)
    scale = torch.where(amax > 0, amax / FP8_E4M3_MAX, torch.ones_like(amax))
    q = (wf / scale.unsqueeze(-2)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    return q, scale


_fp8_columns = quantize_fp8_per_channel


def is_fp8_decl(p: Any, name: str) -> bool:
    """True iff plan `p` declares weight `name` with FP8 E4M3 dtype."""
    if name not in p.kinds:
        return False
    dt = p.kinds[name][2]
    return dt is FP8 or dt == FP8


def _kn_raw(proj: Any, k: int, n: int) -> torch.Tensor:
    """`[k, n]` view of a linear weight stored `[k, n]` (flipped) or `[n, k]`."""
    w = proj.weight.data if hasattr(proj, "weight") else proj.data
    flipped = getattr(proj, WEIGHT_FLIPPED_ATTR, None)
    if flipped is None and getattr(proj, "weight_scale", None) is not None:
        # Qwen4ExpFp8LinearMethod stores [k, n] unless KEEP_VLLM_LAYOUT_ATTR is set.
        flipped = not getattr(proj, KEEP_VLLM_LAYOUT_ATTR, False)
    if tuple(w.shape) == (k, n) and (flipped is not False or k != n):
        return w
    if tuple(w.shape) == (n, k):
        return w.transpose(0, 1)
    raise ValueError(
        f"weight shape {tuple(w.shape)} is neither ({k},{n}) nor ({n},{k})"
    )


def kn(proj: Any, k: int, n: int) -> torch.Tensor:
    """`[k, n]` BF16 view of a linear weight stored `[k, n]` (flipped) or `[n, k]`.

    Supports load-time FP8 projections (`VLLM_TPU_QSA_LOAD_FP8`) by dequantizing
    with `proj.weight_scale` so BF16 megakernel callers compose seamlessly.
    """
    out = _kn_raw(proj, k, n)
    if out.dtype == torch.float8_e4m3fn:
        ws = getattr(proj, "weight_scale", None)
        if ws is None:
            raise ValueError("FP8 projection weight is missing weight_scale")
        scale = ws.data.float().reshape(1, n)
        return (out.float() * scale).to(torch.bfloat16)
    assert out.dtype == torch.bfloat16, out.dtype
    return out


def kn_fp8(proj: Any, k: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`([k, n] FP8 E4M3, [n] f32 scale)` view of a linear weight.

    Reuses load-time FP8 bytes and `weight_scale` zero-requant when present
    (`VLLM_TPU_QSA_LOAD_FP8` / `VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8`), otherwise
    quantizes BF16 per column.
    """
    out = _kn_raw(proj, k, n)
    if out.dtype == torch.float8_e4m3fn:
        ws = getattr(proj, "weight_scale", None)
        if ws is None:
            raise ValueError("FP8 projection weight is missing weight_scale")
        return out, ws.data.float().reshape(n)
    assert out.dtype == torch.bfloat16, out.dtype
    return quantize_fp8_per_channel(out)


def segment_layers(g: Qwen38Geometry, s: int) -> list[int]:
    """Model layer of each kernel layer of segment `s`."""
    q = g.att_every * s + g.att_every - 1
    n = 1 if s == g.L // g.att_every - 1 else g.att_every
    return [q + j for j in range(n)]


def _hc_mix_operands(
    hc: Any, g: Qwen38Geometry
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """`(hdn [W, n_down], [hup_b [k_up, H]])` of one mixing hyper-connection."""
    W, lr = g.NHC * g.H, g.LOWRANK
    down = hc.input_mix_weight_down.weight.data  # [LR, W]
    # A mixer built without the combine (`GatedResidual(use_combine=False)`: the final
    # mixer before lm_head, the MTP draft's included) has no injection; its columns are
    # zero (the greedy tail never reads them).
    inj_w = getattr(hc, "block_inject_weight", None)
    inj = (
        inj_w.weight.data
        if inj_w is not None
        else torch.zeros((g.NHC, W), dtype=down.dtype, device=down.device)
    )  # [NHC, W]
    up = hc.input_mix_weight_up.weight.data
    # `GatedResidual.transpose_up_weight` (VLLM_TPU_HC_UP_PRETRANSPOSE) stores the
    # up projection as [LR, W]; the checkpoint layout is [W, LR]. Both read back as
    # the same [LR, W] operand. Decide by the flag, never by the shape: [LR, W]
    # and the bf16 `down` / transposed `up` share one shape (silent-swap hazard).
    if getattr(hc, "_up_transposed", False):
        assert tuple(down.shape) == (lr, W) and tuple(up.shape) == (lr, W), (
            down.shape,
            up.shape,
        )
        up_lr_w = up
    else:
        assert tuple(down.shape) == (lr, W) and tuple(up.shape) == (W, lr), (
            down.shape,
            up.shape,
        )
        up_lr_w = up.t()
    hdn = torch.cat([down.t(), inj.t()], dim=1)
    hdn = F.pad(hdn, (0, rup(lr + g.NHC, 128) - hdn.shape[1]))
    up_t = F.pad(up_lr_w, (0, 0, 0, rup(lr, 128) - lr))
    return hdn.contiguous(), [
        up_t[:, b * g.H : (b + 1) * g.H].contiguous() for b in range(g.NHC)
    ]


def _shared_gate_up_out_dim(gu: Any) -> int:
    """Output width (`2 * half`) of `shared_expert.gate_up_proj` across BF16, flipped, and load-FP8 layouts."""
    flipped = getattr(gu, WEIGHT_FLIPPED_ATTR, None)
    if flipped is None and getattr(gu, "weight_scale", None) is not None:
        # Qwen4ExpFp8LinearMethod stores [k, n] unless KEEP_VLLM_LAYOUT_ATTR is set.
        flipped = not getattr(gu, KEEP_VLLM_LAYOUT_ATTR, False)
    return int(gu.weight.shape[1] if flipped else gu.weight.shape[0])


def _lin_in(la: Any, g: Any, ex: ExecSpec) -> torch.Tensor:
    """`[H, NLI]` = `[qkv | z | b@BA | a@A_OFF]` from `in_proj_qkvz` + `in_proj_ba`."""
    lay = GDNBlock.lin_in_layout(g, ex)
    qkvz = kn(la.in_proj_qkvz, g.H, lay.QKV + lay.Z)
    ba = kn(la.in_proj_ba, g.H, 2 * lay.vh)
    pad = torch.zeros((g.H, lay.NLI - lay.BA), dtype=qkvz.dtype, device=qkvz.device)
    a_rel = lay.A_OFF - lay.BA
    pad[:, : lay.vh] = ba[:, : lay.vh]
    pad[:, a_rel : a_rel + lay.vh] = ba[:, lay.vh :]
    return torch.cat([qkvz, pad], dim=1).contiguous()


def _lin_in_fp8(la: Any, g: Any, ex: ExecSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """`([H, NLI] FP8, [NLI] f32 scale)` reusing load-time FP8 projections zero-requant."""
    lay = GDNBlock.lin_in_layout(g, ex)
    qkvz_q, qkvz_s = kn_fp8(la.in_proj_qkvz, g.H, lay.QKV + lay.Z)
    ba_q, ba_s = kn_fp8(la.in_proj_ba, g.H, 2 * lay.vh)
    pad_q = torch.zeros((g.H, lay.NLI - lay.BA), dtype=torch.float8_e4m3fn, device=qkvz_q.device)
    pad_s = torch.ones((lay.NLI - lay.BA,), dtype=torch.float32, device=qkvz_s.device)
    a_rel = lay.A_OFF - lay.BA
    pad_q[:, : lay.vh] = ba_q[:, : lay.vh]
    pad_q[:, a_rel : a_rel + lay.vh] = ba_q[:, lay.vh :]
    pad_s[: lay.vh] = ba_s[: lay.vh]
    pad_s[a_rel : a_rel + lay.vh] = ba_s[lay.vh :]
    return (
        torch.cat([qkvz_q, pad_q], dim=1).contiguous(),
        torch.cat([qkvz_s, pad_s], dim=0).contiguous(),
    )


def _shared(mlp: Any, g: Any, ex: ExecSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared expert `(sh13 [H, 2*isr], sh2 [isr, H])`, each half zero-padded to
    `isr`.
    """
    isr = g.IS // ex.R
    gu, down = mlp.shared_expert.gate_up_proj, mlp.shared_expert.down_proj
    half = _shared_gate_up_out_dim(gu) // 2
    w_gu = kn(gu, g.H, 2 * half)
    sh13 = torch.cat(
        [
            F.pad(w_gu[:, :half], (0, isr - half)),
            F.pad(w_gu[:, half:], (0, isr - half)),
        ],
        dim=1,
    )
    w_dn = kn(down, half, g.H)
    sh2 = F.pad(w_dn, (0, 0, 0, isr - half))
    return sh13.contiguous(), sh2.contiguous()


def _shared_fp8(
    mlp: Any, g: Any, ex: ExecSpec
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared expert `(sh13_q, sh13_s, sh2_q, sh2_s)` reusing load-time FP8 zero-requant."""
    isr = g.IS // ex.R
    gu, down = mlp.shared_expert.gate_up_proj, mlp.shared_expert.down_proj
    half = _shared_gate_up_out_dim(gu) // 2
    gu_q, gu_s = kn_fp8(gu, g.H, 2 * half)
    pad_n = isr - half
    if pad_n > 0:
        z_q = torch.zeros((g.H, pad_n), dtype=torch.float8_e4m3fn, device=gu_q.device)
        o_s = torch.ones((pad_n,), dtype=torch.float32, device=gu_s.device)
        sh13_q = torch.cat([gu_q[:, :half], z_q, gu_q[:, half:], z_q], dim=1)
        sh13_s = torch.cat([gu_s[:half], o_s, gu_s[half:], o_s], dim=0)
    else:
        sh13_q, sh13_s = gu_q, gu_s
    dn_q, dn_s = kn_fp8(down, half, g.H)
    if pad_n > 0:
        z_k = torch.zeros((pad_n, g.H), dtype=torch.float8_e4m3fn, device=dn_q.device)
        sh2_q = torch.cat([dn_q, z_k], dim=0)
    else:
        sh2_q = dn_q
    return (
        sh13_q.contiguous(),
        sh13_s.contiguous(),
        sh2_q.contiguous(),
        dn_s.contiguous(),
    )


def head_groups(model: Any, g: Qwen38Geometry) -> list[list[int]]:
    """Layers before the first QSA layer, split so a PLE layer starts a group."""
    groups: list[list[int]] = []
    for i in range(g.att_every - 1):
        if not groups or model.model.layers[i].ple is not None:
            groups.append([])
        groups[-1].append(i)
    return groups


SMALL_OPERAND_BYTES = 32 << 20


def pack_segment_operands(
    model: Any,
    g: Qwen38Geometry,
    s: int,
    spec: ModelSpec,
    ex: ExecSpec,
    layer_ids: list[int] | None = None,
    head: bool = False,
    boundary: bool = False,
) -> list[torch.Tensor]:
    """This rank's segment-`s` (or head group `layer_ids`) weight operands.

    Flattened in `plan.w_names` order. `boundary`: operands torch_tpu would
    re-lay out on every call of the compiled program are passed in a layout it
    keeps: "smalls" as `[L * S / 128, 128]` (the segment call restores
    `[L, 1, S]` under jit, see `build_segment_call(flat_smalls=True)`), and
    views as fresh tensors (a view keeps its base's device layout).
    """
    p = planner.plan(spec, ex)
    L = spec.config.L
    ids = segment_layers(g, s) if layer_ids is None else layer_ids
    layers = [model.model.layers[i] for i in ids]
    assert len(layers) == L, (len(layers), L)
    gi = g.inner(ex.R, L, head)
    gdn = layers if head else layers[1:]
    lay = GDNBlock.lin_in_layout(gi, ex) if gdn else None
    q = layers[0]
    dev = q.mlp.gate.weight.device
    W = g.NHC * g.H

    w: dict[str, Any] = {}
    sm: dict[str, torch.Tensor] = {}

    def row(name: str, j: int, val: torch.Tensor) -> None:
        if name not in sm:
            sm[name] = torch.zeros(
                (L, p.smalls_layout[name][1]), dtype=torch.float32, device=dev
            )
        sm[name][j, : val.numel()] = val.reshape(-1).float()

    if not head:
        inj = q.attn_hyper_connection.block_inject_weight.weight.data.t()
        w["qsa_out_hinj"] = F.pad(inj, (0, 128 - g.NHC))[None]
        w["o_proj"] = kn(q.self_attn.o_proj, g.NH // ex.R * g.HD, g.H)[None]
        row("qsa_out_hcn", 0, q.attn_hyper_connection.hc_norm.weight.data)

    if gdn:
        assert lay is not None
        hcs = [_hc_mix_operands(layer.attn_hyper_connection, g) for layer in gdn]
        w["gdn_hdn"] = torch.stack([h[0] for h in hcs])
        for b in range(g.NHC):
            w[f"gdn_hup{b}"] = torch.stack([h[1][b] for h in hcs])
        in_s_all = out_s_all = None
        if is_fp8_decl(p, "lin_in"):
            li_fp8 = [_lin_in_fp8(layer.linear_attn, gi, ex) for layer in gdn]
            w["lin_in"] = torch.stack([x[0] for x in li_fp8])
            in_s_all = torch.stack([x[1] for x in li_fp8])
        else:
            w["lin_in"] = torch.stack([_lin_in(layer.linear_attn, gi, ex) for layer in gdn])
        if is_fp8_decl(p, "lin_out"):
            lo_fp8 = [kn_fp8(layer.linear_attn.out_proj, lay.Z, g.H) for layer in gdn]
            w["lin_out"] = torch.stack([x[0] for x in lo_fp8])
            out_s_all = torch.stack([x[1] for x in lo_fp8])
        else:
            w["lin_out"] = torch.stack(
                [kn(layer.linear_attn.out_proj, lay.Z, g.H) for layer in gdn]
            )
        for idx, (j, layer) in enumerate(enumerate(gdn, start=L - len(gdn))):
            la = layer.linear_attn
            row("gdn_hcn", j, layer.attn_hyper_connection.hc_norm.weight.data)
            row("in_s", j, in_s_all[idx] if in_s_all is not None else torch.ones(lay.NLI, device=dev))
            row("out_s", j, out_s_all[idx] if out_s_all is not None else torch.ones(g.H, device=dev))
            row("conv", j, la.conv1d.weight.data.float().reshape(lay.QKV, 4).t())
            row("alog", j, la.A_log.data)
            row("dtb", j, la.dt_bias.data)
            row("gnorm", j, la.norm.weight.data)

    hcs = [_hc_mix_operands(layer.mlp_hyper_connection, g) for layer in layers]
    w["moe_hdn"] = torch.stack([h[0] for h in hcs])
    for b in range(g.NHC):
        w[f"moe_hup{b}"] = torch.stack([h[1][b] for h in hcs])
    w["router"] = torch.stack([kn(layer.mlp.gate, g.H, g.E) for layer in layers])
    sh13_s_all = sh2_s_all = None
    if is_fp8_decl(p, "sh13") and is_fp8_decl(p, "sh2"):
        sh_fp8 = [_shared_fp8(layer.mlp, gi, ex) for layer in layers]
        w["sh13"] = torch.stack([x[0] for x in sh_fp8])
        sh13_s_all = torch.stack([x[1] for x in sh_fp8])
        w["sh2"] = torch.stack([x[2] for x in sh_fp8])
        sh2_s_all = torch.stack([x[3] for x in sh_fp8])
    else:
        shared = [_shared(layer.mlp, gi, ex) for layer in layers]
        w["sh13"] = torch.stack([sh[0] for sh in shared])
        w["sh2"] = torch.stack([sh[1] for sh in shared])
        if is_fp8_decl(p, "sh13"):
            w["sh13"], sh13_s_all = quantize_fp8_per_channel(w["sh13"])
        if is_fp8_decl(p, "sh2"):
            w["sh2"], sh2_s_all = quantize_fp8_per_channel(w["sh2"])
    e13, e2, es = [], [], []
    for layer in layers:
        a, b_, c = pack_expert_views_layer(layer.mlp, gi, ex, p.tk["e13"], p.tk["e2"])
        e13.append(a)
        e2.append(b_)
        es.append(c)
    w["e13"], w["e2"], w["es"] = tuple(e13), tuple(e2), torch.stack(es)
    for j, layer in enumerate(layers):
        row("moe_hcn", j, layer.mlp_hyper_connection.hc_norm.weight.data)
        row("sh_gate", j, layer.mlp.shared_expert_gate.weight.data)
        row("sh13_s", j, sh13_s_all[j] if sh13_s_all is not None else torch.ones(2 * (gi.IS // ex.R), device=dev))
        row("sh2_s", j, sh2_s_all[j] if sh2_s_all is not None else torch.ones(g.H, device=dev))

    S = p.smalls_width
    smalls = torch.zeros((L, 1, S), dtype=torch.float32, device=dev)
    for name, val in sm.items():
        o, width = p.smalls_layout[name]
        smalls[:, 0, o : o + width] = val
    out: list[torch.Tensor] = []
    for name in p.w_names:
        if name == "smalls":
            out.append(smalls.reshape(-1, 128).clone() if boundary else smalls)
        elif name == "final_norm":
            out.append(torch.zeros((1, W), dtype=torch.float32, device=dev))
        elif name in ("e13", "e2"):
            out.extend(w[name])
        elif name == "es":
            # [L, EW, 1, X] -> [L, EW, X]: no rank-4 operand at the torch boundary
            # (see below); unpack_local_weight restores the singleton under jit.
            t = w[name]
            out.append(t.reshape(*t.shape[:-3], t.shape[-3] * t.shape[-2], t.shape[-1]))
        else:
            nt, tk = p.nt[name], p.tk[name]
            t = w[name]
            k_in = t.shape[-2]
            if k_in < nt * tk:
                t = F.pad(t, (0, 0, 0, nt * tk - k_in))
            # Merged tile dims ([..., nt * tk, N]); the kernel's unpack_local_weight
            # splits them under jit. A rank-4 operand is re-laid out by torch_tpu
            # on every call (q40 j-c2430942: ~1.8 ms/step of execute_as_strided).
            out.append(t.contiguous())
    if boundary:
        # torch_tpu re-materializes (eager as_strided, every call) a device
        # buffer whose history has an in-place slice write or a view; clone()
        # keeps that history, a host round-trip does not (the small operands:
        # 'smalls', the expert scales, the HC injection weight).
        out = [
            t.cpu().to(t.device)
            if t.numel() * t.element_size() <= SMALL_OPERAND_BYTES
            else (t.clone() if t._base is not None else t)
            for t in out
        ]
    return out


def own_operands(ops: list[torch.Tensor]) -> tuple[list[torch.Tensor], int]:
    """Kernel operands as non-view tensors, and how many were views.

    torch_tpu re-materializes a view operand with an eager as_strided program
    on every call of the compiled program that takes it. A contiguous view at
    storage offset 0 is detached (same storage, no copy); any other view is
    cloned (only small operands, such as the expert-scale reshape, are views).
    """
    out, fixed = [], 0
    for t in ops:
        if t._base is None:
            out.append(t)
            continue
        fixed += 1
        if t.is_contiguous() and t.storage_offset() == 0:
            out.append(t.detach())
        else:
            out.append(t.clone())
    return out, fixed
