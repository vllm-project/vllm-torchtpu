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
"""Per-rank operands of the Qwen3.8 whole-step kernel from loaded vLLM `qwen4_exp`
modules.

The whole-step spec (`wholestep.spec.wholestep_spec(first="qsa")`) runs model layers
`first_layer .. first_layer + L - 1` with kernel layer `j` a QSA layer when `j %
att_every == 0`
and a GDN layer otherwise; every layer has the MoE sublayer. GDN / MoE / HC operands are
the
segment packer's (`qwen38_weights`); the QSA layer adds `qkvg` (`[q_h | gate_h]` per
local head
then the rank's K and V head, the stock `q_proj` / `k_proj` / `v_proj` views), `idx_w`
(`indexer.index_qk_proj`), `o_proj` and its norms.

Every operand is returned as its own freshly allocated base tensor unless it already is
a
whole contiguous parameter (the routed experts): a view (a `reshape` of a stack, a
transposed
weight) reaches the torch_tpu bridge through `execute_as_strided`, a full copy on every
call
(q32: 1.8 ms/step).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vllm_torchtpu.megakernel import planner
from vllm_torchtpu.megakernel.blocks.gdn import GDNBlock
from vllm_torchtpu.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.models.qwen38 import Qwen38Geometry
from vllm_torchtpu.megakernel.ops import FP8
from vllm_torchtpu.megakernel.spec import ModelSpec

from .qwen38_weights import _hc_mix_operands, _lin_in, _shared, kn
from .weight_collector import get_routed_experts, pack_expert_views_layer


def own_operand(t: torch.Tensor) -> torch.Tensor:
    """`t` itself if the bridge can pass it as is, else a fresh contiguous base tensor.

    Passed as is: a contiguous, offset-0 tensor that is a base (e.g. a fresh stack) or a
    whole
    parameter (the routed-expert `w13` / `w2`). Any view — including a transposed
    parameter
    (`kn` of an `[n, k]` weight) — reaches torch_tpu through `execute_as_strided`, a
    copy on
    every call (agent-1a, q39: parameter views are part of the leftover copies).
    """
    plain = t.is_contiguous() and t.storage_offset() == 0
    if plain and (t._base is None or isinstance(t, torch.nn.Parameter)):
        return t
    return fresh_copy(t)


def fresh_copy(t: torch.Tensor) -> torch.Tensor:
    """A copy of `t` that is the fresh result of an op (`cat` of two halves along dim
    0), in
    `t`'s shape. `empty_like().copy_()` writes the new base in place, the history class
    torch_tpu
    re-materialises per call (w10 c1: the 32 MiB host round-trip covered 7 of 114
    operands; the
    ~18 big reshaped stacks still went through `copy_`). 0-d tensors are host
    round-tripped."""
    if t.dim() == 0:
        return t.cpu().to(t.device)
    if t.shape[0] < 2:
        return torch.cat([t, t[:0]], dim=0)
    return torch.cat(t.split((t.shape[0] + 1) // 2, dim=0), dim=0)


def qkvg_operand(attn: Any, g: Any, R: int) -> torch.Tensor:
    """`[H, nh * 2 * HD + 2 * HD]`: the rank's `q_proj` columns (per head `[q | gate]`),
    K, V."""
    nh, hd = g.NH // R, g.HD
    q = kn(attn.q_proj, g.H, nh * 2 * hd)
    k = kn(attn.k_proj, g.H, hd)
    v = kn(attn.v_proj, g.H, hd)
    return torch.cat([q, k, v], dim=1)


def _fp8_columns(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`w [..., K, N]` as FP8 E4M3 with per-column (`N`) f32 scales `[..., N]`."""
    wf = w.float()
    amax = wf.abs().amax(dim=-2)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    return (wf / scale.unsqueeze(-2)).to(torch.float8_e4m3fn), scale


def _hc_fp8(w: dict, row: Any, prefix: str, nhc: int, layer_js: list[int]) -> None:
    """Quantize `<prefix>_hdn` / `<prefix>_hup<b>` in `w` (FP8 HC weights) and write
    their per-column scales to the smalls rows of `layer_js`."""
    q, s = _fp8_columns(w[f"{prefix}_hdn"])
    w[f"{prefix}_hdn"] = q
    ups = []
    for b in range(nhc):
        qb, sb = _fp8_columns(w[f"{prefix}_hup{b}"])
        w[f"{prefix}_hup{b}"] = qb
        ups.append(sb)
    up_s = torch.cat(ups, dim=-1)
    for i, j in enumerate(layer_js):
        row(f"{prefix}_hdn_s", j, s[i])
        row(f"{prefix}_hup_s", j, up_s[i])


def _dense_fp8(
    w: dict, row: Any, name: str, scale: str, layer_js: list[int], chunk: int = 4
) -> None:
    """Quantize the stacked dense weight `w[name]` `[n, K, N]` (FP8 dense projections,
    spec `dense_fp8`) and write its per-column scales into the `scale` rows of
    `layer_js`. `chunk` layers at a time: the f32 transient of a whole stack is up to
    0.7 GiB (`lin_in`), allocated after the KV pool."""
    t = w[name]
    parts = [_fp8_columns(t[i : i + chunk]) for i in range(0, t.shape[0], chunk)]
    w[name] = torch.cat([q for q, _ in parts])
    s = torch.cat([sc for _, sc in parts])
    for i, j in enumerate(layer_js):
        row(scale, j, s[i])


def pack_tail(tail: tuple, p: Any, g: Qwen38Geometry, ex: ExecSpec, row: Any) -> dict:
    """A packer's greedy-tail weights for `tail` = `(final HC mixer, lm_head, vocab
    shard[, draft vocab ids])`, its smalls rows written with `row` (`tail_hcn`, and
    per `GreedyHead` `tail_lm_s` / `tail_lm_id`) into the last layer's slot."""
    from vllm_torchtpu.megakernel.wholestep.tail import LM_ID, LM_SCALE

    hc, lm, V, *ids = tail
    vocab_ids = ids[0] if ids else None
    assert (vocab_ids is not None) == (LM_ID in p.smalls_layout), "draft vocab vs spec"
    w, hcn, lm_s = pack_tail_operands(
        hc, lm, V, g, ex, fp8=LM_SCALE in p.smalls_layout, vocab_ids=vocab_ids
    )
    row("tail_hcn", hcn)
    if lm_s is not None:
        row(LM_SCALE, lm_s)
    if vocab_ids is not None:
        row(LM_ID, draft_vocab_row(vocab_ids, ex.R).to(lm.weight.device))
    return w


def pack_tail_operands(
    hc: Any,
    lm: Any,
    V: int,
    g: Qwen38Geometry,
    ex: ExecSpec,
    fp8: bool = False,
    vocab_ids: np.ndarray | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    """The greedy tail's weights (`wholestep_spec(tail=...)`): the final HC mixer
    (`GatedResidual(use_combine=False)`: no injection, zero columns) and `lm_head` in
    bank-sized column blocks (`tail.vocab_chunks`, the last padded), both BF16 as
    loaded; `fp8`: `lm_head` as FP8 with per-column scales. `vocab_ids`: the draft
    vocabulary (`qwen38_draft_vocab.draft_vocab_ids`); this rank's `V` columns are
    then its slice of those ids (`_draft_vocab_columns`). Returns `(weights,
    tail_hcn row, tail_lm_s row or None)`."""
    from vllm_torchtpu.megakernel.wholestep.tail import vocab_chunk_width, vocab_chunks

    hdn, ups = _hc_mix_operands(hc, g)
    w = {"tail_hdn": hdn[None]}
    for b in range(g.NHC):
        w[f"tail_hup{b}"] = ups[b][None]
    if vocab_ids is None:
        lm_kn = kn(lm, g.H, V)
    else:
        lm_kn = _draft_vocab_columns(lm, g.H, vocab_ids, ex.R)
        assert lm_kn.shape[1] == V, (lm_kn.shape, V)
    scales = []
    for name, c0, width in vocab_chunks(V, vocab_chunk_width(ex)):
        blk = lm_kn[:, c0 : c0 + width]
        blk = F.pad(blk, (0, width - blk.shape[1]))
        if fp8:
            blk, s = _fp8_columns(blk)
            scales.append(s)
        w[name] = blk[None]
    return w, hc.hc_norm.weight.data, torch.cat(scales) if fp8 else None


def draft_vocab_row(vocab_ids: np.ndarray, R: int) -> torch.Tensor:
    """This rank's `tail_lm_id` row: the token ids of its draft-vocabulary columns."""
    from vllm.distributed.parallel_state import get_tp_group

    mine = vocab_ids.reshape(R, -1)[get_tp_group().rank_in_group]
    return torch.from_numpy(mine.astype(np.float32))


def _draft_vocab_columns(lm: Any, H: int, vocab_ids: np.ndarray, R: int,
                         piece: int = 4096) -> torch.Tensor:
    """`[H, n]` BF16 lm_head columns of this rank's draft-vocabulary slice (`n =
    len(vocab_ids) // R`), gathered from the vocab-parallel shards `piece` rows at a
    time, not the whole head at once. Every rank runs the same device ops at the same
    shapes (only index values differ): the ranks' eager programs must not diverge."""
    from vllm.distributed.parallel_state import get_tp_group

    shard = int(lm.weight.shape[0])  # vocab rows per rank (contiguous, rank order)
    rows = kn(lm, H, shard).t()  # [shard, H]
    mine = vocab_ids.reshape(R, -1)[get_tp_group().rank_in_group].astype(np.int64)
    owner, local = mine // shard, mine % shard
    out = rows.new_zeros((len(mine), H))
    for p0 in range(0, shard, piece):
        p1 = min(shard, p0 + piece)
        got = _gather_ranks(rows[p0:p1])  # rank r's rows p0..p1 at r * (p1 - p0)
        inside = (local >= p0) & (local < p1)
        src = np.where(inside, owner * (p1 - p0) + local - p0, 0)
        pick = got[torch.from_numpy(src).to(out.device)]
        out = torch.where(torch.from_numpy(inside).to(out.device)[:, None], pick, out)
    return out.t()


def _gather_ranks(t: torch.Tensor) -> torch.Tensor:
    """`[R * n, ...]`: every TP rank's `t` `[n, ...]`, in rank order (FP8 as bytes)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    if t.dtype == torch.float8_e4m3fn:
        return _gather_ranks(t.view(torch.uint8)).view(torch.float8_e4m3fn)
    return tensor_model_parallel_all_gather(t.contiguous(), dim=0)


def expert_copy_operands(
    mlps: list[Any], gi: Any, ex: ExecSpec, copies: int, es_own: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """This rank's `copies` copy slots per layer, placed as `default_eplb_cores` places
    them: slot `k` of rank `r` in layer `j` holds expert `(j + k) % ER` of rank
    `(r + 1 + k % (R - 1)) % R`. Returns `e13x` (one `[copies, H, 2 IR]` per layer),
    `e2x` (one `[copies, IR, H]` per layer), `esx` `[L * copies, 1, 2 IR + H]` (the 3-D
    operand form) and the `ecopy` rows `[L, E]`. Every rank sends its experts
    `(j + k) % ER`, `k < copies`, in one all-gather per layer and keeps its slots'.
    The big copies stay per layer: one stacked tensor would hold them twice while
    it is built."""
    import dataclasses

    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.megakernel.models.qwen35 import encode_eplb_ecopy

    R, ER = ex.R, gi.E // ex.R
    me = get_tp_group().rank_in_group
    k = torch.arange(copies)
    keep = [((me + 1 + i % (R - 1)) % R) * copies + i for i in range(copies)]
    e13x, e2x, esx = [], [], []
    for j, (mlp, es) in enumerate(zip(mlps, es_own, strict=True)):
        experts = get_routed_experts(mlp)
        send = ((j + k) % ER).to(es.device)
        for out, w in ((e13x, experts.w13_weight), (e2x, experts.w2_weight), (esx, es)):
            out.append(_gather_ranks(w.data[send])[keep])
    gl = dataclasses.replace(gi, L=len(mlps), e_slots=ER + copies)
    ecopy = torch.tensor(np.asarray(encode_eplb_ecopy(gl, R)))
    return tuple(e13x), tuple(e2x), torch.cat(esx), ecopy


def pack_wholestep_operands(
    model: Any,
    g: Qwen38Geometry,
    spec: ModelSpec,
    ex: ExecSpec,
    layer_ids: list[int],
    tail: tuple | None = None,
    flat_smalls: bool = False,
) -> list[torch.Tensor]:
    """This rank's whole-step operands, flattened in `plan.w_names` order.

    `tail` = `(final HC mixer, lm_head, vocab shard[, draft vocab ids])` for a spec
    with the greedy tail (`wholestep_spec(tail=...)`, the MTP draft step): its mixer
    and `lm_head` weights.
    `flat_smalls`: "smalls" as `[L * S / 128, 128]` with no write history, as
    `pack_segment_operands(boundary=True)`: torch_tpu re-lays an `[L, 1, S]` buffer
    with in-place writes out per call (the MK draft's `L = 1`); the call reshapes
    every operand to its planned shape under jit.
    """
    p = planner.plan(spec, ex)
    L = spec.config.L
    assert len(layer_ids) == L, (len(layer_ids), L)
    layers = [model.model.layers[i] for i in layer_ids]
    att = [j for j in range(L) if j % g.att_every == 0]
    gdn_j = [j for j in range(L) if j % g.att_every != 0]
    for j in att:
        assert layers[j].layer_type == "full_attention", (
            layer_ids[j],
            layers[j].layer_type,
        )
    for j in gdn_j:
        assert layers[j].layer_type == "linear_attention", (
            layer_ids[j],
            layers[j].layer_type,
        )
    gi = g.inner(ex.R, L)
    lay = GDNBlock.lin_in_layout(gi, ex) if gdn_j else None
    dev = layers[0].mlp.gate.weight.device

    w: dict[str, Any] = {}
    sm: dict[str, torch.Tensor] = {}

    def row(name: str, j: int, val: torch.Tensor) -> None:
        if name not in sm:
            sm[name] = torch.zeros(
                (L, p.smalls_layout[name][1]), dtype=torch.float32, device=dev
            )
        sm[name][j, : val.numel()] = val.reshape(-1).float()

    # QSA layers: HC(attention) mix, projections, indexer, o_proj, norms.
    hcs = [_hc_mix_operands(layers[j].attn_hyper_connection, g) for j in att]
    w["qsa_full_hdn"] = torch.stack([h[0] for h in hcs])
    for b in range(g.NHC):
        w[f"qsa_full_hup{b}"] = torch.stack([h[1][b] for h in hcs])
    w["qkvg"] = torch.stack([qkvg_operand(layers[j].self_attn, g, ex.R) for j in att])
    w["idx_w"] = torch.stack(
        [kn(layers[j].self_attn.indexer.index_qk_proj, g.H, 5 * 128) for j in att]
    )
    w["o_proj"] = torch.stack(
        [kn(layers[j].self_attn.o_proj, g.NH // ex.R * g.HD, g.H) for j in att]
    )
    for j in att:
        a = layers[j].self_attn
        row("qsa_full_hcn", j, layers[j].attn_hyper_connection.hc_norm.weight.data)
        row("qsa_qn", j, a.q_norm.weight.data)
        row("qsa_kn", j, a.k_norm.weight.data)
        row("qsa_iqn", j, a.indexer.q_layernorm.weight.data)
        row("qsa_ikn", j, a.indexer.k_layernorm.weight.data)

    # GDN layers (as the segment packer).
    if gdn_j:
        assert lay is not None
        gl = [layers[j] for j in gdn_j]
        hcs = [_hc_mix_operands(layer.attn_hyper_connection, g) for layer in gl]
        w["gdn_hdn"] = torch.stack([h[0] for h in hcs])
        for b in range(g.NHC):
            w[f"gdn_hup{b}"] = torch.stack([h[1][b] for h in hcs])
        w["lin_in"] = torch.stack([_lin_in(layer.linear_attn, gi, ex) for layer in gl])
        w["lin_out"] = torch.stack(
            [kn(layer.linear_attn.out_proj, lay.Z, g.H) for layer in gl]
        )
        for j in gdn_j:
            la = layers[j].linear_attn
            row("gdn_hcn", j, layers[j].attn_hyper_connection.hc_norm.weight.data)
            row("in_s", j, torch.ones(lay.NLI, device=dev))
            row("out_s", j, torch.ones(g.H, device=dev))
            row("conv", j, la.conv1d.weight.data.float().reshape(lay.QKV, 4).t())
            row("alog", j, la.A_log.data)
            row("dtb", j, la.dt_bias.data)
            row("gnorm", j, la.norm.weight.data)

    # MoE (every layer).
    hcs = [_hc_mix_operands(layer.mlp_hyper_connection, g) for layer in layers]
    w["moe_hdn"] = torch.stack([h[0] for h in hcs])
    for b in range(g.NHC):
        w[f"moe_hup{b}"] = torch.stack([h[1][b] for h in hcs])
    w["router"] = torch.stack([kn(layer.mlp.gate, g.H, g.E) for layer in layers])
    shared = [_shared(layer.mlp, gi, ex) for layer in layers]
    w["sh13"] = torch.stack([sh[0] for sh in shared])
    w["sh2"] = torch.stack([sh[1] for sh in shared])
    e13, e2, es = [], [], []
    for layer in layers:
        a, b_, c = pack_expert_views_layer(layer.mlp, gi, ex, p.tk["e13"], p.tk["e2"])
        e13.append(a)
        e2.append(b_)
        es.append(c)
    w["e13"], w["e2"], w["es"] = tuple(e13), tuple(e2), torch.stack(es)
    if "e13x" in p.weight_decls:  # spec expert_slots: copies of other ranks' experts
        copies = p.weight_decls["e13x"].lead_dims[0]
        w["e13x"], w["e2x"], w["esx"], ecopy = expert_copy_operands(
            [layer.mlp for layer in layers], gi, ex, copies, es
        )
        for j in range(L):
            row("ecopy", j, ecopy[j].to(dev))
    for j, layer in enumerate(layers):
        row("moe_hcn", j, layer.mlp_hyper_connection.hc_norm.weight.data)
        row("sh_gate", j, layer.mlp.shared_expert_gate.weight.data)
        row("sh13_s", j, torch.ones(2 * (gi.IS // ex.R), device=dev))
        row("sh2_s", j, torch.ones(g.H, device=dev))

    if tail is not None:  # final HC mixer (last layer's slot) + lm_head [H, V shard]
        w.update(pack_tail(tail, p, g, ex, lambda name, val: row(name, L - 1, val)))

    # VLLM_TPU_MK_DENSE_FP8 (spec dense_fp8): every dense weight the spec declares FP8.
    dense = [(n, f"{n}_s", att) for n in ("qkvg", "idx_w", "o_proj")]
    dense += [("lin_in", "in_s", gdn_j), ("lin_out", "out_s", gdn_j)]
    dense += [("sh13", "sh13_s", list(range(L))), ("sh2", "sh2_s", list(range(L)))]
    for name, scale, js in dense:
        decl = p.weight_decls.get(name)
        if decl is not None and decl.dtype == FP8:
            _dense_fp8(w, row, name, scale, js)
    if "moe_hdn_s" in p.smalls_layout:  # VLLM_TPU_MK_HC_FP8 (spec hc_fp8)
        _hc_fp8(w, row, "qsa_full", g.NHC, att)
        if gdn_j:
            _hc_fp8(w, row, "gdn", g.NHC, gdn_j)
        _hc_fp8(w, row, "moe", g.NHC, list(range(L)))
    if "tail_hdn_s" in p.smalls_layout:  # VLLM_TPU_MK_DRAFT_HC_FP8 (spec tail_hc_fp8)
        _hc_fp8(w, row, "tail", g.NHC, [L - 1])

    smalls = torch.zeros((L, 1, p.smalls_width), dtype=torch.float32, device=dev)
    for name, val in sm.items():
        o, width = p.smalls_layout[name]
        smalls[:, 0, o : o + width] = val
    out: list[torch.Tensor] = []
    for name in p.w_names:
        if name == "smalls":
            out.append(smalls.reshape(-1, 128).cpu().to(dev) if flat_smalls else smalls)
        elif name == "final_norm":
            out.append(torch.zeros((1, g.NHC * g.H), dtype=torch.float32, device=dev))
        elif name in ("e13", "e2", "e13x", "e2x"):
            out.extend(w[name])
        elif (
            name == "es"
        ):  # [L, EW, 1, X] -> 3-D [L*EW, 1, X]; the call reshapes it back
            out.append(w[name].reshape(-1, *w[name].shape[2:]))
        elif name == "esx":  # already 3-D [L * copies, 1, X]
            out.append(w[name])
        else:
            nt, tk = p.nt[name], p.tk[name]
            t = w[name]
            k_in = t.shape[-2]
            if k_in < nt * tk:
                t = F.pad(t, (0, 0, 0, nt * tk - k_in))
            # 3-D [L*nt, tk, N] (the call reshapes to [L, nt, tk, N]): torch_tpu re-lays
            # out
            # 4-D operands through execute_as_strided on every call.
            out.append(t.reshape(-1, tk, t.shape[-1]))
    return [own_operand(t) for t in out]
