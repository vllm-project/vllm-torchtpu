# SPDX-License-Identifier: Apache-2.0
"""TPU_DSPARK_DRAFT_STAGE: the DSpark draft layer stack + draft lm_head as one Pallas kernel per rank
(kernels/experimental/mkb/draft_stage.full_call), in place of the per-op draft forward of
`DSparkProposer._dflash_forward_and_sample` at the listed draft buckets (rows t).

The kernel streams every draft weight once per step through one VMEM ring (a pre-tiled copy built here at arm,
~714 MiB per rank; the original weights stay for the other buckets) and runs the served TP all-reduce, draft
attention and DCP pair-merge bodies in-kernel. Same precision class as the served step (bf16 operands, f32
accumulation, the served bf16 all-reduce), not bitwise: the in-kernel GEMM / norm / act differ from XLA's fusions by
~1-2 bf16 ulp (gate: keyed fingerprint mismatch rate + served GSM8K, levers/poststep/f1/F1.md).

`arm` runs once after the draft loads and its pair merge is armed, collectively over the TP group; it refuses (and
nothing changes) unless the deployment is the one the kernel implements.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import PartitionSpec as P
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

NAMES = ("emb", "cs", "seq_lens", "block_tables", "qsl", "dcp_rank", "meta", "rank", "wt", "nw_in", "nw_post", "qn",
         "kn", "caches")


def parse_buckets(spec: str) -> tuple[int, ...]:
    out = []
    for item in spec.replace(";", ",").split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    return tuple(sorted(set(out)))


def ar_mode(rows: int) -> str | None:
    """The served draft all-reduce form for `rows` rows (pallas_all_reduce env rules): "flat" (one-level, direct or
    viewed: same per-element order), "hier_full", or None (RH or another form the kernel does not have)."""
    rh_min = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS
    if rh_min > 0 and rows >= rh_min:
        return None
    hier_min = envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS
    if hier_min > 0 and rows >= hier_min and envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS > 0:
        return "hier_full" if envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE == "full" else None
    return "flat"


# The largest draft bucket the stage compiles for within its 62 MiB VMEM limit (ring depth 6: 60 MiB at 96 rows,
# deviceless tpu7x at the c32 draft geometry).
MAX_ROWS = 96


def stage_ar_mode(rows: int) -> str | None:
    """The all-reduce form the stage runs at `rows`: the served form (`ar_mode`), or the two-level full form where
    the served one is the recursive-halving kernel's with bf16 partial sums (the draft's at 64-96 rows at c32: draft
    all-reduces never take the int8 modes, which run bf16 there) and the two-level kernel is armed in full mode. Its
    in-kernel body takes any row count that is a multiple of 8 (TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS bounds only the
    standalone call). Both round bf16 partial sums; the stage is not bitwise to the served step either way. None: no
    form."""
    mode = ar_mode(rows)
    if (mode is None and envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE != "f32"
            and envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE == "full"
            and envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS > 0):
        return "hier_full"
    return mode


@dataclasses.dataclass
class DraftStage:
    op: object
    buckets: tuple
    block: int
    vs: int
    rank: torch.Tensor          # [1, 1] i32 mesh index
    meta: torch.Tensor          # [1, 2] i32 (peer mesh index, dcp rank): layer 0's draft_pair_meta
    dcp_rank: torch.Tensor      # [1] i32
    wt: torch.Tensor            # [tiles, 6144, 512] bf16
    nw_in: torch.Tensor         # [L + 1, h] f32 (last: final norm)
    nw_post: torch.Tensor       # [L, h] f32
    qn: torch.Tensor            # [L, d] f32
    kn: torch.Tensor            # [L, d] f32
    attns: list                 # the draft layers' Attention modules (caches, metadata key)
    rotary: object
    laid_out: bool = False      # logits in the fast Markov kernel's layout (full_call blocks_out)
    ref: dict = dataclasses.field(default_factory=dict)  # f32 reference inputs (CHECK=f32): ws, lm_head, geometry

    def serves(self, rows: int) -> bool:
        return rows in self.buckets

    def logits(self, emb: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """bf16 draft logits shard: [t, vs] for every row (the caller slices the request rows), or with `laid_out`
        the request rows as [block, padded_rows(t // block), padded_vocab(vs)] (`markov_draft_laid_out`'s input)."""
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        if isinstance(md, dict):
            md = md[self.attns[0].layer_name]
        cs = self.rotary.cos_sin_cache.index_select(0, positions.to(torch.int64))
        return self.op(
            emb.contiguous(), cs, md.seq_lens, md.block_tables, md.query_start_loc, self.dcp_rank, self.meta,
            self.rank, self.wt, self.nw_in, self.nw_post, self.qn, self.kn, [a.kv_cache for a in self.attns])


def _mm32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [t, k] f32 @ w [k, n] bf16 to f32 accuracy whatever the dot precision: x as three bf16-exact parts, w's
    values exact in f32 (products exact, f32 accumulation)."""
    wf = w.to(torch.float32)
    hi = x.to(torch.bfloat16).to(torch.float32)
    r = x - hi
    mid = r.to(torch.bfloat16).to(torch.float32)
    lo = (r - mid).to(torch.bfloat16).to(torch.float32)
    return hi @ wf + mid @ wf + lo @ wf


def _norm32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w


def ref32_logits(stage: "DraftStage", emb: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """TPU_DSPARK_DRAFT_STAGE_CHECK=f32: the stage's computation with f32 activations and accumulation (residual,
    norms, rope, act, all-reduces, lm_head in f32; dots to f32 accuracy). The attention is the served op
    (layer.self_attn.attn) on bf16 q / k / v, as in both bf16 paths. [t, vs] f32."""
    from vllm.distributed import tensor_model_parallel_all_reduce as ar

    g = stage.ref
    eps, rd, hq, d = g["eps"], g["rd"], g["hq"], g["d"]
    limit, alpha, beta = g["swiglu"]
    t = emb.shape[0]
    cs = stage.rotary.cos_sin_cache.index_select(0, positions.to(torch.int64)).to(torch.float32)
    half = rd // 2
    cos, sin = cs[:, None, :half], cs[:, None, half:rd]

    def rope(x):
        x1, x2 = x[..., :half], x[..., half:rd]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rd:]], dim=-1)

    res = emb.to(torch.float32)
    for i, (wqkv, wo, wgu, wd) in enumerate(g["ws"]):
        h = _norm32(res, stage.nw_in[i], eps)
        qkv = _mm32(h, wqkv)
        q = qkv[:, : hq * d].reshape(t, hq, d)
        k = qkv[:, hq * d: (hq + 1) * d].reshape(t, 1, d)
        v = qkv[:, (hq + 1) * d:]
        q = rope(_norm32(q, stage.qn[i], eps)).reshape(t, hq * d)
        k = rope(_norm32(k, stage.kn[i], eps)).reshape(t, d)
        a = stage.attns[i](q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16))
        res = res + ar(_mm32(a.to(torch.float32), wo))
        h2 = _norm32(res, stage.nw_post[i], eps)
        y = _mm32(h2, wgu)
        ff = y.shape[-1] // 2
        gate = torch.clamp(y[:, :ff], max=limit)
        up = torch.clamp(y[:, ff:], min=-limit, max=limit)
        res = res + ar(_mm32(gate * torch.sigmoid(alpha * gate) * (up + beta), wd))
    hf = _norm32(res, stage.nw_in[len(g["ws"])], eps)
    lm = g["lm_head"]                         # [vs, h] bf16
    step = -(-lm.shape[0] // 8)
    return torch.cat([_mm32(hf, lm[j: j + step].t()) for j in range(0, lm.shape[0], step)], dim=-1)


def ref32_drafts(dm, logits: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """The vocab-parallel Markov K-step loop (dspark._dflash_forward_and_sample) on f32 logits [R, K, vs], the
    Markov bias in f32. [R, K] target ids."""
    import torch.nn.functional as F
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.spec_decode.vocab_parallel_argmax import reduce_shard_argmax_pairs, shard_argmax_pair

    w2 = dm.markov_w2_shard.to(torch.float32)
    out = []
    for i in range(logits.shape[1]):
        e = dm.markov_embed(prev)
        if dm._markov_cast_dtype is not None:
            e = e.to(dm._markov_cast_dtype)
        scores = logits[:, i] + F.linear(e.to(torch.float32), w2)
        if dm.vocab_shard_pad_mask is not None:
            scores = scores.masked_fill(dm.vocab_shard_pad_mask, float("-inf"))
        pair = shard_argmax_pair(scores, dm.vocab_shard_start)
        ids = reduce_shard_argmax_pairs(tensor_model_parallel_all_gather(pair, dim=-1), dm.lm_head.tp_size)
        prev = dm.map_draft_to_target(ids)
        out.append(prev)
    return torch.stack(out, dim=1)


def _make_op(mesh, cfg: dict):
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mkbb

    axis = mesh.axis_names[0]
    tab = np.asarray(cfg["tab"], np.int32) if cfg["tab"] else np.zeros((16, cfg["n"]), np.int32)

    def body(emb, cs, seq_lens, block_tables, qsl, dcp_rank, meta, rank, wt, nw_in, nw_post, qn, kn, caches):
        t, h = emb.shape
        mp = -(-t // 16) * 16
        mode = stage_ar_mode(t)
        d, rd = cfg["d"], cfg["rd"]
        half = rd // 2
        csf = cs.astype(jnp.float32)
        c = jnp.pad(jnp.concatenate([csf[:, :half], csf[:, :half]], 1), ((0, 0), (0, d - rd)))
        s = jnp.pad(jnp.concatenate([csf[:, half:rd], csf[:, half:rd]], 1), ((0, 0), (0, d - rd)))
        scal, ncol = cda.window_scalars(seq_lens, block_tables, qsl, max_query_len=cfg["block"],
                                        sliding_window=cfg["window"], page_size=caches[0].shape[1], dcp=cfg["dcp"],
                                        head_ranks=cfg["head_ranks"], rank=dcp_rank.reshape(-1)[0])
        e = jnp.pad(emb, ((0, mp - t), (0, 0))) if mp != t else emb
        y = DS.full_call(t=t, rows=mp, h=h, hq=cfg["hq"], d=d, ff=cfg["ff"], vs=cfg["vs"], n=cfg["n"],
                         layers=cfg["layers"], ar_mode=mode, eps=cfg["eps"], swiglu=cfg["swiglu"], rd=rd, emb=e,
                         cos2=c, sin2=s, nw_in=nw_in, nw_post=nw_post, qn=qn, kn=kn, wt=wt, caches=list(caches),
                         meta=meta.reshape(2), scalars=scal, num_cols=ncol, window=cfg["window"],
                         sm_scale=cfg["sm_scale"], rank=rank.reshape(1), tab=tab, block=cfg["block"],
                         emb_reduced=True, attend_opt=cfg["opt"], dcp=cfg["dcp"], head_ranks=cfg["head_ranks"],
                         k_scale=cfg["k_scale"], v_scale=cfg["v_scale"],
                         **({"blocks_out": t // cfg["block"]} if cfg["laid_out"] else {}))
        return y if cfg["laid_out"] else y[:t]

    specs = tuple(P(axis) for _ in NAMES)

    def fake(emb, *args):
        if cfg["laid_out"]:
            from vllm_torchtpu.kernels.collectives import markov_argmax
            return emb.new_empty((cfg["block"], markov_argmax.padded_rows(emb.shape[0] // cfg["block"]),
                                  markov_argmax.padded_vocab(cfg["vs"])))
        return emb.new_empty((emb.shape[0], cfg["vs"]))

    return mkbb._jax_op("pallas::dspark_draft_stage", mesh, body, NAMES, specs, P(axis), fake,
                        list_names=("caches",), over={})


def _gather(obj) -> list:
    tp = parallel_state.get_tp_group()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, obj, group=tp.cpu_group)
    return seen


def arm(draft_model, block_size: int):
    """Build the stage op and its weight stream; None (logged) when the deployment is not the one it implements.
    Collective over the TP group."""
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mkbb
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.dspark import matrix_weight

    buckets = parse_buckets(envs.TPU_DSPARK_DRAFT_STAGE)
    tp = parallel_state.get_tp_group()
    model = draft_model.model
    layers = list(model.layers)
    refusal = None
    armed = par.armed_for(tuple(int(r) for r in tp.ranks))
    if armed is None or not armed.rank_ordered:
        refusal = "the Pallas all-reduce is not armed rank-ordered over the TP group"
    bad = [b for b in buckets if stage_ar_mode(b) is None or b % 8 or b > MAX_ROWS]
    if refusal is None and bad:
        refusal = (f"buckets {bad}: no in-kernel all-reduce form (an f32 RH, or no two-level kernel in full mode), "
                   f"not a multiple of 8, or past {MAX_ROWS} rows")
    if (refusal is None and any(stage_ar_mode(b) != "flat" for b in buckets)
            and not mkbb._ar_tab(armed, 5)):
        refusal = "a two-level bucket, but the two-level all-reduce's layout table is not built"
    attns = [layer.self_attn.attn for layer in layers]
    impls = [a.impl for a in attns]
    if refusal is None and any(getattr(i, "sharded_draft_dcp", None) is None for i in impls):
        refusal = "draft attention is not DCP-sharded"
    if refusal is None and any(getattr(a, "draft_pair_meta", None) is None for a in attns):
        refusal = "the draft pair merge (block) is not armed"
    if refusal is None:
        sd = impls[0].sharded_draft_dcp
        if "pair_merge_block" not in sd["ops"] or sd["dcp"] != 2 or sd["kv_head_replicas"] < 2:
            refusal = "not the folded pair merge with DCP 2"
        elif len({i.sliding_window for i in impls}) != 1 or any(i.use_causal_mask for i in impls):
            refusal = "draft layers differ in window or are causal"
    ws = []
    if refusal is None:
        for layer in layers:
            row = [matrix_weight(layer.self_attn.qkv_proj, torch.bfloat16),
                   matrix_weight(layer.self_attn.o_proj, torch.bfloat16),
                   matrix_weight(layer.mlp.gate_up_proj, torch.bfloat16),
                   matrix_weight(layer.mlp.down_proj, torch.bfloat16)]
            if any(w is None for w in row):
                refusal = "a draft weight is not a bf16 matrix (plain or column blocks)"
                break
            ws.append(row)
        if refusal is None and draft_model.lm_head.weight.dtype != torch.bfloat16:
            refusal = "the draft lm_head is not bf16"
    me = int(armed.rank[0, 0]) if armed is not None else -1
    meta = None if refusal else [int(x) for x in attns[0].draft_pair_meta.reshape(-1).tolist()]
    if meta is not None and (meta[0] != (me ^ 1) or meta[1] != me % 2):
        refusal = f"pair meta {meta} is not (mesh index ^ 1, mesh index % 2) at mesh index {me}"
    seen = _gather(dict(refusal=refusal, buckets=buckets))
    if any(s["refusal"] for s in seen) or len({s["buckets"] for s in seen}) != 1:
        logger.warning("TPU_DSPARK_DRAFT_STAGE=%s not armed: %s", envs.TPU_DSPARK_DRAFT_STAGE,
                       [s["refusal"] for s in seen])
        return None

    a0 = layers[0].self_attn
    impl = impls[0]
    sd = impl.sharded_draft_dcp
    act = layers[0].mlp.act_fn
    scale = float(getattr(getattr(draft_model, "logits_processor", None), "scale", 1.0) or 1.0)
    extra = None
    if getattr(a0, "v_scale", None) is not None or scale != 1.0:
        extra = "draft v_scale or a logit scale (not in the kernel)"
    elif not getattr(a0.rotary_emb, "is_neox_style", True):
        extra = "non-NeoX rope"
    seen = _gather(extra)
    if any(seen):
        logger.warning("TPU_DSPARK_DRAFT_STAGE not armed: %s", seen)
        return None
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda

    device = ws[0][0].device
    wt = full_stream_torch([w[0] for w in ws], [w[1] for w in ws], [w[2] for w in ws], [w[3] for w in ws],
                           draft_model.lm_head.weight, device)
    hq = impl.num_heads
    cfg = dict(n=int(armed.mesh.size), tab=mkbb._ar_tab(armed, 5), block=block_size, window=impl.sliding_window,
               dcp=2, head_ranks=min(2, sd["kv_head_replicas"]), hq=hq, d=impl.head_size,
               rd=int(a0.rotary_emb.rotary_dim), ff=ws[0][3].shape[0], vs=draft_model.lm_head.weight.shape[0],
               layers=len(layers), eps=float(layers[0].input_layernorm.variance_epsilon),
               swiglu=(act.swiglu_limit, act.alpha, act.beta), sm_scale=float(impl.scale),
               opt=frozenset(cda.attend_opt()), k_scale=sd["k_scale"], v_scale=sd["v_scale"],
               laid_out=bool(envs.TPU_DSPARK_MARKOV_KERNEL_FAST))
    f32 = lambda x: x.detach().to(torch.float32)
    nw_in = torch.stack([f32(norm_hoist.gemma_weight(lyr.input_layernorm)) for lyr in layers]
                        + [f32(norm_hoist.gemma_weight(model.norm))]).contiguous()
    nw_post = torch.stack([f32(norm_hoist.gemma_weight(lyr.post_attention_layernorm)) for lyr in layers]).contiguous()
    qn = torch.stack([f32(norm_hoist.gemma_weight(lyr.self_attn.q_norm)) for lyr in layers]).contiguous()
    kn = torch.stack([f32(norm_hoist.gemma_weight(lyr.self_attn.k_norm)) for lyr in layers]).contiguous()
    op = _make_op(armed.mesh, cfg)
    stage = DraftStage(op=op, buckets=buckets, block=block_size, vs=cfg["vs"], rank=armed.rank,
                       meta=attns[0].draft_pair_meta.reshape(1, 2).to(torch.int32),
                       dcp_rank=attns[0].draft_dcp_rank.reshape(1).to(torch.int32), wt=wt, nw_in=nw_in,
                       nw_post=nw_post, qn=qn, kn=kn, attns=attns, rotary=a0.rotary_emb, laid_out=cfg["laid_out"])
    if envs.TPU_DSPARK_DRAFT_STAGE_CHECK == "f32":
        stage.ref = dict(ws=ws, lm_head=draft_model.lm_head.weight, eps=cfg["eps"], rd=cfg["rd"], hq=hq,
                         d=cfg["d"], swiglu=cfg["swiglu"])
    logger.info("TPU_DSPARK_DRAFT_STAGE: draft stage armed for draft buckets %s (mesh index %d, %d layers, stream "
                "%d tiles = %.0f MiB, AR %s)", buckets, me, len(layers), wt.shape[0],
                wt.numel() * 2 / 2**20, [stage_ar_mode(b) for b in buckets])
    return stage


def _pretile_torch(w: torch.Tensor, trans: bool = False) -> torch.Tensor:
    """draft_stage.pretile in torch (the same layout)."""
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS

    if trans:
        w = w.t()
    k, n = w.shape
    cpt = DS.SLOT_K // k
    span = cpt * DS.SLOT_N
    tiles = -(-n // span)
    wp = torch.nn.functional.pad(w, (0, tiles * span - n))
    return wp.reshape(k, tiles, cpt, DS.SLOT_N).permute(1, 2, 0, 3).reshape(tiles, cpt * k, DS.SLOT_N)


def full_stream_torch(wqkv, wo, wgu, wd, lm_head, device) -> torch.Tensor:
    """draft_stage.full_stream in torch, filled part by part into one preallocated buffer."""
    layers = len(wo)
    parts = [(wqkv[0], False)]
    for i in range(layers):
        parts += [(wo[i], False), (wgu[i], False), (wd[i], False),
                  (lm_head, True) if i == layers - 1 else (wqkv[i + 1], False)]
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS

    def ntiles(w, tr):
        k, n = (w.shape[1], w.shape[0]) if tr else w.shape
        return -(-n // ((DS.SLOT_K // k) * DS.SLOT_N))

    total = sum(ntiles(w, tr) for w, tr in parts)
    out = torch.empty((total, DS.SLOT_K, DS.SLOT_N), dtype=torch.bfloat16, device=device)
    j = 0
    for w, tr in parts:
        t = _pretile_torch(w.detach().to(torch.bfloat16), tr)
        out[j:j + t.shape[0]].copy_(t)
        j += t.shape[0]
        del t
    return out
