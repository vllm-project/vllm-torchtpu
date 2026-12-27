# SPDX-License-Identifier: Apache-2.0
"""F0 baseline of the c16 post-step (levers/poststep/FOLD_PLAN.md section 4): the device work the served c16 bundle runs
after the backbone, per rank on the 8-rank TP mesh, at served shapes with random weights, T = 8 R (R = 1..4 requests,
K = 7, 1 + K rows per request).

Served programs (bundle env + TPU_SPEC_FULL_VERIFY_KERNEL + TPU_SAMPLER_TOPP_VMEM_KERNEL, census j-17f97839) and what
this module runs for each. "served" = the served JAX / Pallas body called as is; "copy" = a JAX copy of the torch
code (torch_tpu programs cannot run inside a JAX program; same ops, shapes and dtypes, not bitwise-checked):

  L589a (verify head)  copy: hidden row gather; served: fp8_lm_head (kernels/fp8_lm_head.py); copy: logits
                       all-gather + [T, 8, vs] -> [T, vocab] relayout (T8), or the split head's row all-to-all
                       (runner.compute_verify_logits_split, T >= 16: TPU_SPEC_VERIFY_ROW_SPLIT_HEAD/_BONUS)
  pallas (row gather)  served body: spec_row_gather_in_bounds `logits[idx]` (T8; the split head has no gather)
  L589b (keyed verify) copy: sample_bonus (temperature, softmax, top-p mask, keyed gumbel, argmax) with the served
                       top-p threshold kernel topp_vmem.vmem_threshold (topp_vmem.SERVE_ROWS) or its XLA search
                       topp_vmem.served_threshold (other row counts); served: top_p_sample.top_p_rows(full=True)
                       (FVK) per 8 rows; copy: keyed streams, synthetic accept + assemble; served:
                       tp_all_reduce.all_gather_small for the split blocks
  pallas (ctx-KV)      copy: aux concat, column-parallel fc, Gemma hidden_norm, K/V matmul, k_norm, partial NeoX
                       rope; served: all_gather_small (fc), cp_draft_attention.write_layers (write_runs_batched)
  draft (DSpark)       copy: embedding gather, norms, q/k norms, rope, qkv / o / gate_up / down / lm_head matmuls,
                       SwiGLU-OAI; served: pallas_all_reduce._op_body (draft AR, the per-T served form),
                       cp_draft_attention.attend_cached (raw, pagemask+pf3), pair_lse_merge.exchange_block,
                       markov_argmax (lanes)
  pad / idx / sub / strided  copy: the tiny int programs (their served cost is mostly per-program overhead)

Every program body sits in jax.named_scope("seg_<x>") blocks (w = weight GEMMs, ar = draft all-reduces, markov,
attn = attend / pair merge / KV write / q exchange, samp = sampler + verify, glue = the rest); mb --prof sums op time
per scope (prof_segs_us).

Cases (factories f(T, cfg), plug-in specs "vllm_torchtpu.kernels.experimental.mkb.tools.post_c16:<name>"):
  post_c16          every program, served order, an optimization barrier between programs (no cross-program
                    overlap, as served)
  post_c16_head     L589a + the row-gather program       post_c16_samp   L589b
  post_c16_ctxkv    the ctx-KV program                   post_c16_draft  the draft program
  post_c16_small    pad / idx / sub / strided
  post_c16_ovl      post_c16 without the barriers (what XLA overlaps in one program; not served)

Env: POST_ENV is force-set at import (the bundle's flags the pieces read). Do not import c16b_cases / c32b_cases in the
same process (they force their own env).
"""

import dataclasses
import functools
import math
import os

POST_ENV = {
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824",
    "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": "16",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "24",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE": "bf16",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS": "2",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS": "0",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q": "0",
    "TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS": "8",
    "TPU_TP_PALLAS_SMALL_ALL_GATHER": "1",
    "TPU_TP_QAR_MIN_TOKENS": "1024",           # target only; the draft op drops qar (draft_op_args)
    "TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS": "0",
    "TPU_DRAFT_ATTEND_OPT": "pagemask+pf3",
    "TPU_DRAFT_DCP_PAIR_MERGE": "1",
    "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK": "1",
    "TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS": "1",
    "TPU_DSPARK_MARKOV_KERNEL": "1",
    "TPU_DSPARK_MARKOV_KERNEL_LANES": "1",
    "TPU_SAMPLER_TOPP_BF16_COARSE": "1",
    "TPU_SAMPLER_TOPP_VMEM_KERNEL": "1",
    "TPU_SAMPLER_TOP_P_KERNEL": "1",
    "TPU_SPEC_FULL_VERIFY_KERNEL": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS": "16",
    "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS": "1",
    "TPU_TIGHT_VMEM": "1",
}
for _k, _v in POST_ENV.items():
    os.environ[_k] = _v

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402

F32, BF16, I32, E4M3 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.float8_e4m3fn
EPS = 1e-6
SWIGLU = (7.0, 1.702, 1.0)  # MiniMaxM3MLP SwiGLU-OAI (limit, alpha, beta), as c16b_cases
MASKED = float("-inf")


@dataclasses.dataclass(frozen=True)
class Geom:
    """Per-rank served geometry (MiniMax-M3.1 DSpark draft at TP8, DCP2; census j-17f97839 shapes)."""
    n: int = 8
    h: int = 6144
    vocab: int = 200064
    d: int = 128
    hq: int = 8             # draft query heads per rank (1 KV head per rank pair, head_ranks 2)
    ff: int = 1536          # draft MLP intermediate per rank (gate_up [h, 2 ff])
    layers: int = 5
    k: int = 7              # draft block (sample_from_anchor: K query tokens)
    aux: int = 5            # target aux layers [3, 17, 31, 45, 59]
    markov_r: int = 256
    rope_dim: int = 64
    page: int = 128
    window: int = 4096
    dcp: int = 2
    head_ranks: int = 2
    pages: int = 2048       # draft KV pages per layer per rank (served 22764; only addressing depends on it)
    pages_per_seq: int = 1024
    ctx: int = 40000        # context length of every request
    max_pos: int = 65536    # rope cache rows (served 1M; a gather of 8 rows either way)
    bonus_rows: int = 8     # padded_num_reqs at R <= 8

    @property
    def vs(self):
        return self.vocab // self.n

    @property
    def q(self):
        return self.hq * self.d

    @property
    def qkv(self):
        return self.q + 2 * self.d

    @property
    def fc(self):
        return self.h // self.n

    @property
    def kvw(self):
        return self.layers * 2 * self.d

    @property
    def vp(self):
        from vllm_torchtpu.kernels.collectives import markov_argmax
        return markov_argmax.padded_vocab(self.vs)


def _rank():
    return lax.axis_index("x").astype(I32)


def _scope(name):
    return jax.named_scope(f"seg_{name}")


# ---- served collectives --------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _ar_args(n, hidden):
    """The draft op's arguments (pallas_all_reduce.arm -> draft_op_args: no qdq / qar) over the mb mesh order."""
    from jax.sharding import Mesh

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
    from vllm_torchtpu.kernels.experimental.mkb.tools import mb
    if jax.devices()[0].platform == "tpu":
        devs = mb._devices(n)
    else:
        from jax.experimental import topologies
        devs = list(topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices[:n])
    mesh = Mesh(np.array(devs), ("x",))
    max_bytes = min(envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES, kernel.MAX_VIEW_BYTES)
    direct_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS, 0)
    return par.draft_op_args((mesh, max_bytes, direct_rows, 0, 0, par._hier_table(mesh, n, hidden),
                              par._rh_table(mesh, n)))


def draft_all_reduce(x, n, interpret):
    if interpret:
        return lax.psum(x, "x")
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    return par._op_body(*_ar_args(n, x.shape[1]), rh_mode="bf16")(x, _rank().reshape(1, 1))


def gather_small(x, n, interpret):
    """pallas_all_reduce.tp_all_gather (dim 0) by the armed Pallas small all-gather."""
    if interpret:
        return lax.all_gather(x, "x", axis=0, tiled=True)
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
    return kernel.all_gather_small(x, _rank().reshape(1), n)


# ---- elementwise copies --------------------------------------------------------------------------------------------

def gemma_norm(x, w):
    """GemmaRMSNorm with the hoisted weight (TPU_MINIMAX_M3_NORM_WEIGHT_HOIST: w = 1 + w, f32)."""
    xf = x.astype(F32)
    return (xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS) * w.astype(F32)).astype(x.dtype)


def add_norm(xa, res, w):
    r = (xa.astype(F32) + res.astype(F32)).astype(xa.dtype)
    return gemma_norm(r, w), r


def rope(x, cs):
    """Partial NeoX rope on the first rope_dim dims of x [T, heads, D]; cs [T, rope_dim] = (cos | sin) bf16."""
    half = cs.shape[-1] // 2
    cos, sin = cs[:, None, :half].astype(F32), cs[:, None, half:].astype(F32)
    x1, x2 = x[..., :half].astype(F32), x[..., half:2 * half].astype(F32)
    out = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)
    return jnp.concatenate([out, x[..., 2 * half:]], axis=-1)


def rope_rows(table, starts, per, t):
    """The rope cache rows of `per` consecutive positions from each request's start (dynamic slices: a gather of the
    [max_pos, rope_dim] table relayouts the whole table per call on TPU), padded to t rows."""
    rows = [lax.dynamic_slice_in_dim(table, starts[i], per, 0) for i in range(starts.shape[0])]
    cs = jnp.concatenate(rows, 0)
    return jnp.pad(cs, ((0, t - cs.shape[0]), (0, 0)))


def embed_rows(table, ids, start, vs):
    """Vocab-parallel embedding rows of distinct ids (zero outside this rank's shard), one dynamic slice each (XLA's
    gather of a [vs, h] table goes to a SparseCore data-format call over the whole table)."""
    rows = [lax.dynamic_slice_in_dim(table, jnp.clip(ids[i] - start, 0, vs - 1), 1, 0) for i in range(ids.shape[0])]
    e = jnp.concatenate(rows, 0)
    ok = (ids >= start) & (ids < start + vs)
    return jnp.where(ok[:, None], e, jnp.zeros_like(e))


def pair_all_gather(q, n):
    """head_group.all_gather(q, dim=1) over the DCP pair (r, r ^ 1): XLA all-gather [2, T, H, D] -> [T, 2H, D]."""
    groups = [[j, j + 1] for j in range(0, n, 2)]
    try:
        g2 = lax.all_gather(q, "x", axis=0, axis_index_groups=groups)       # [2, T, H, D]
    except Exception:  # noqa: BLE001  (no axis_index_groups support: one collective permute)
        peer = lax.ppermute(q, "x", [(j, j ^ 1) for j in range(n)])
        r = lax.axis_index("x") % 2
        return jnp.where(r == 0, jnp.concatenate([q, peer], 1), jnp.concatenate([peer, q], 1))
    return jnp.concatenate([g2[0], g2[1]], axis=1)


def mm(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(x.dtype)


def act(y):
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    return dense_stage.ref_act(y, *SWIGLU)


# keyed RNG (rejection_sampler.stream_keys / keyed_uniform, int32 wrapping arithmetic)
_GOLDEN, _STREAM_SALT, _ROW_MULT = -1640531527, 0x632BE5AB, -1640531535
_FMIX_C1, _FMIX_C2 = -2048144789, -1028477387


def _fmix32(x):
    x = x ^ lax.shift_right_logical(x, 16)
    x = x * jnp.int32(_FMIX_C1)
    x = x ^ lax.shift_right_logical(x, 13)
    x = x * jnp.int32(_FMIX_C2)
    return x ^ lax.shift_right_logical(x, 16)


def stream_keys(counter, rows, stream, row0=0):
    salt = (stream * _STREAM_SALT) & 0xFFFFFFFF
    salt = salt - (1 << 32) if salt >= (1 << 31) else salt
    base = _fmix32(counter * jnp.int32(_GOLDEN) + jnp.int32(salt))
    r = jnp.arange(rows, dtype=I32) + row0
    return _fmix32(base ^ (r * jnp.int32(_ROW_MULT)))


def keyed_uniform(keys, vocab):
    from vllm_torchtpu.kernels.top_p_sample import uniform_from_key
    return uniform_from_key(jnp.arange(vocab, dtype=I32)[None, :], keys[:, None])


# ---- programs (per rank) -------------------------------------------------------------------------------------------

def head_program(o, hidden, g: Geom, t, interpret):
    """L589a + the row-gather program: (bonus logits, target logits) this rank samples.
    T8: every bonus row [8, vocab] and every target row [T, vocab]; T >= 16: this rank's blocks [1, vocab] and
    [T / n, vocab] (split head + split bonus)."""
    from vllm_torchtpu.kernels.fp8_lm_head import fp8_lm_head
    n = g.n
    with _scope("glue"):
        x = jnp.take(hidden, o["logits_idx"], axis=0)
    with _scope("w"):
        shard = fp8_lm_head(x, o["w8"], o["s8"], interpret=interpret)  # [T, vs] bf16
    if t < 16:
        with _scope("glue"):
            gl = lax.all_gather(shard, "x", axis=0, tiled=True)  # [n T, vs]
            full = gl.reshape(n, t, g.vs).transpose(1, 0, 2).reshape(t, n * g.vs)[:, :g.vocab]
            # spec_row_gather_in_bounds (its own served program)
            # spec_gather_bonus_and_target_logits as served at T8: torch index_select, an out-of-bounds filling
            # gather (the census pallas program: pad_maximum [8, vocab] + vocab-chunk gathers), not the in-bounds op
            bonus = jnp.take(full, o["bonus_idx"], axis=0, mode="fill", fill_value=0)
            target = jnp.take(full, o["target_idx"], axis=0, mode="fill", fill_value=0)
        return bonus, target
    with _scope("glue"):
        bshard = jnp.take(shard, o["bonus_idx"], axis=0)                  # [8, vs]
        tshard = jnp.take(shard, o["target_idx"], axis=0)                 # [T, vs]
        send = jnp.concatenate([tshard.reshape(n, t // n, g.vs), bshard.reshape(n, g.bonus_rows // n, g.vs)], 1)
        recv = lax.all_to_all(send, "x", 0, 0, tiled=True)                 # [n, T/n + 1, vs]
        block = recv.transpose(1, 0, 2).reshape(send.shape[1], n * g.vs)[:, :g.vocab]
        per = t // n
    return block[per:], block[:per]


def sample_bonus(logits, temps, top_p, u, interpret):
    """rejection_sampler.sample_bonus (top-p only, apply_top_k False) on bf16 logits [rows, vocab]."""
    from vllm_torchtpu.layers.adapter.sample import topp_vmem
    is_greedy = temps <= 1e-5
    safe = jnp.where(temps == 0.0, jnp.ones_like(temps), temps)
    scaled = logits / safe
    probs = jax.nn.softmax(scaled.astype(F32), axis=-1).astype(scaled.dtype)
    rows = logits.shape[0]
    p = top_p.reshape(rows).astype(F32)
    if rows in topp_vmem.SERVE_ROWS and not interpret:
        thr = topp_vmem.vmem_threshold(probs, p)
    else:
        thr = topp_vmem.served_threshold(probs, p)
    topp = jnp.where(probs >= thr[:, None], scaled, jnp.asarray(MASKED, scaled.dtype))
    masked = jnp.where(top_p < 1.0, topp, scaled)
    uc = jnp.clip(u, jnp.finfo(F32).tiny, 1.0 - jnp.finfo(F32).eps)
    noisy = masked.astype(F32) + (-jnp.log(-jnp.log(uc)))
    final = jnp.where(is_greedy, logits.astype(F32), noisy)
    return jnp.argmax(final, axis=-1).astype(I32)


def verify_rows(logits, draft, temps, top_p, keys, interpret):
    """top_p_sample.recover_full: (token, argmax, p(draft) bits) int32 [rows, 3], 8 rows per kernel call."""
    from vllm_torchtpu.kernels import top_p_sample as tps
    rows, vocab = logits.shape
    outs = []
    for lo in range(0, rows, tps.ROWS):
        hi = min(lo + tps.ROWS, rows)
        params = jnp.stack([temps[lo:hi].astype(F32), top_p[lo:hi].astype(F32)])
        out = tps.top_p_rows(logits[lo:hi].reshape(hi - lo, vocab // 128, 128), keys[lo:hi], params,
                             draft[lo:hi], interpret=interpret, full=True)
        outs.append(out[: hi - lo, :3])
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs)


def samp_program(o, bonus, target, g: Geom, t, interpret):
    """L589b: the keyed full verify (synthetic accept) -> tokens [8, 1 + K] and the advanced counter."""
    n, rb, kk = g.n, g.bonus_rows, g.k + 1
    counter = o["counter"][0]
    split = t >= 16
    with _scope("samp"):
        temps_b = o["temps"].astype(BF16)[:, None]   # params in the bonus logits' dtype (_keyed_params_dtype)
        top_p_b = o["top_p"].astype(BF16)[:, None]
        if split:
            r0 = _rank()
            kb = stream_keys(counter, 1, 2, r0)
            sel = lambda a: lax.dynamic_slice_in_dim(a, r0, 1, 0)  # noqa: E731
            tok = sample_bonus(bonus, sel(temps_b), sel(top_p_b), keyed_uniform(kb, g.vocab), interpret)
            bonus_tok = gather_small(tok.reshape(1, 1), n, interpret).reshape(rb)
        else:
            kb = stream_keys(counter, rb, 2)
            bonus_tok = sample_bonus(bonus, temps_b, top_p_b, keyed_uniform(kb, g.vocab), interpret)
        seg = o["segment_ids"]
        rt, rp = o["temps"][seg], o["top_p"][seg]
        accept_u = keyed_uniform(stream_keys(counter, t, 0), 1).reshape(t)
        keys = stream_keys(counter, t, 1)
        if split:
            per = t // n
            r0 = _rank() * per
            blk = lambda a: lax.dynamic_slice_in_dim(a, r0, per, 0)  # noqa: E731
            words = verify_rows(target, blk(o["draft_ids"]), blk(rt), blk(rp), blk(keys), interpret)
            words = gather_small(words, n, interpret)
        else:
            words = verify_rows(target, o["draft_ids"], rt, rp, keys, interpret)
        recovered, p_draft = words[:, 0], lax.bitcast_convert_type(words[:, 2], F32)
        # synthetic accept (conditional rate per draft slot) and the [reqs, 1 + K] assembly, padded to rb rows
        reqs = t // kk
        grp = o["group_indices"]
        acc = (accept_u < o["rates"][jnp.minimum(grp, g.k - 1)]) & (p_draft >= 0)
        acc = acc.reshape(reqs, kk)
        n_acc = jnp.sum(jnp.cumprod(acc[:, : g.k].astype(I32), axis=1), axis=1)
        drafts = o["draft_ids"].reshape(reqs, kk)
        rec = recovered.reshape(reqs, kk)
        col = jnp.arange(kk)[None, :]
        nxt = jnp.where(col < n_acc[:, None], drafts, jnp.where(col == n_acc[:, None],
                        jnp.where(n_acc[:, None] == g.k, bonus_tok[:reqs, None], rec), -1))
        nxt = jnp.pad(nxt, ((0, rb - reqs), (0, 0)), constant_values=-1)
    return nxt.astype(I32), (counter + 1).reshape(1)


def ctxkv_program(o, aux, g: Geom, t, interpret):
    """MiniMaxM3DSparkModel.store_context_kv (ONE_KV_WRITE + CONTEXT_KV_CAT): every draft layer's K/V of the
    step's T target tokens into its DCP-sharded cache. Returns the new caches."""
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    n, d, nl = g.n, g.d, g.layers
    with _scope("glue"):
        aux = jnp.concatenate([aux[i] for i in range(g.aux)], axis=-1)    # [T, 5 h]
    with _scope("w"):
        part = mm(aux, o["wfc"])                                               # [T, h / n] (column parallel)
    with _scope("attn"):
        gath = gather_small(part, n, interpret)                                 # [n T, h / n]
        ctx = gemma_norm(gath.reshape(n, t, g.fc).transpose(1, 0, 2).reshape(t, g.h), o["nw_hidden"])
    with _scope("w"):
        kv = mm(ctx, o["wkv"])                                                 # [T, L * 2 * d]
    with _scope("attn"):
        cs = rope_rows(o["rope"], o["ctx_seq_lens"] - 8, 8, t)
        keys, vals = [], []
        for i in range(nl):
            k = kv[:, (2 * i) * d:(2 * i + 1) * d].reshape(t, 1, d)
            v = kv[:, (2 * i + 1) * d:(2 * i + 2) * d].reshape(t, 1, d)
            k = rope(gemma_norm(k, o[f"kn_{i}"]), cs)
            keys.append(k)
            vals.append(v)
        caches = cda.write_layers(
            [o[f"cache_{i}"] for i in range(nl)], jnp.stack(keys), jnp.stack(vals), o["ctx_seq_lens"],
            o["block_tables"], o["ctx_qsl"], dcp=g.dcp, head_ranks=g.head_ranks, rank=_rank() % g.dcp,
            k_scale=None, v_scale=None, interpret=interpret)
    return caches


def draft_program(o, caches, next_ids, z, g: Geom, t, interpret, pk=frozenset()):
    """DSparkProposer folded draft step (_dflash_folded_forward_and_sample): the K-token query block of every
    request through the 5 draft layers, the draft LM head shard and the fused Markov chain -> drafts [R, K]."""
    from vllm_torchtpu.kernels.collectives import markov_argmax, pair_lse_merge
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
    n, d, kq = g.n, g.d, g.k
    # F1 probe: swap the Pallas piece in where `pk` names it (draft_stage module doc)
    _mm = (lambda x, w: DS.dot_wk(x, w, tn=512)) if "mm" in pk else mm
    _norm = (lambda x, w: DS.gnorm(x, w, eps=EPS)) if "norm" in pk else gemma_norm
    _add_norm = (lambda a, b, w: DS.add_norm(a, b, w, eps=EPS)) if "norm" in pk else add_norm
    _qkn = (lambda x, w: DS.gnorm(x, w, eps=EPS)) if "qkn" in pk else gemma_norm
    _rope = DS.rope if "rope" in pk else rope
    _act = ((lambda y: DS.act(y, SWIGLU)) if "act" in pk else
            (lambda y: DS.act(y, SWIGLU, op16=True)) if "act16" in pk else act)
    reqs = t // 8
    rows = reqs * kq
    r = _rank()
    with _scope("glue"):
        # dflash._build_inputs_next_tokens (GLUE_FOLD: positions from the target lengths), traced in the program
        nt = next_ids.astype(I32)
        num_reqs = o["num_reqs"][0]
        ridx = jnp.arange(reqs, dtype=I32)
        safe = jnp.minimum(ridx, jnp.maximum(num_reqs - 1, 0))
        valid = (ridx < num_reqs).astype(I32)[:, None]
        tq = o["ctx_qsl"]
        lengths = o["ctx_seq_lens"][safe]
        start_pos = (lengths - (tq[safe + 1] - tq[safe]))[:, None] * valid
        last_pos = (lengths - 1)[:, None]
        num_valid = jnp.sum((nt != -1).astype(I32), axis=1)
        base = jnp.take_along_axis(nt, (jnp.maximum(num_valid, 1) - 1)[:, None], axis=1)[:, 0]
        anchor = jnp.where(base == -1, o["mask_id"][0], base)
        is_verify = (o["draft_lengths"][safe][:, None] > 0).astype(I32)
        base_pos = is_verify * (start_pos + num_valid[:, None]) + (1 - is_verify) * ((last_pos + 1) * valid)
        draft_seq_lens = jnp.minimum(base_pos[:, 0] + kq, g.max_pos - 1)
        # the block's distinct tokens: each request's anchor and the mask token (served: 2 rows at R1, broadcast)
        uniq = embed_rows(o["emb"], jnp.concatenate([anchor, o["mask_id"][:1]]), r * g.vs, g.vs)  # [R + 1, h]
        sel = np.array([[i] + [reqs] * (kq - 1) for i in range(reqs)], np.int32).reshape(rows)
        emb = jnp.concatenate([uniq[j:j + 1] for j in sel], 0)
        emb = jnp.pad(emb, ((0, t - rows), (0, 0))) + z.astype(BF16)
    with _scope("ar"):
        res = emb if ("seg" in pk or "segT" in pk or "seg2" in pk or "full" in pk or "fullc" in pk) else draft_all_reduce(emb, n, interpret)
    with _scope("glue"):
        cs = rope_rows(o["rope"], jnp.minimum(base_pos[:, 0], g.max_pos - kq), kq, t)
    dcp_rank = r % g.dcp
    meta = jnp.stack([r ^ 1, dcp_rank]).reshape(1, 2)
    hsum = None
    new_caches = list(caches)
    if "full" in pk or "fullc" in pk:
        return _draft_full(o, new_caches, emb, cs, draft_seq_lens, anchor, meta, dcp_rank, g, t, rows, reqs,
                           real="fullc" in pk, ctx="x" in pk)
    if "seg2" in pk:
        return _draft_layers_seg2(o, new_caches, emb, cs, draft_seq_lens, anchor, meta, dcp_rank, g, t, rows, reqs)
    if "seg" in pk or "segT" in pk:
        return _draft_layers_seg(o, new_caches, emb, cs, draft_seq_lens, anchor, meta, dcp_rank, g, t, rows, reqs,
                                 pretiled="segT" in pk)
    for i in range(g.layers):
        with _scope("w"):
            if hsum is None:
                h = _norm(res, o[f"nw_in_{i}"])
            else:
                h, res = _add_norm(hsum, res, o[f"nw_in_{i}"])
            qkv = _mm(h, o[f"wqkv_{i}"])
        with _scope("glue"):
            q = _qkn(qkv[:, :g.q].reshape(t, g.hq, d), o[f"qn_{i}"])
            k = _qkn(qkv[:, g.q:g.q + d].reshape(t, 1, d), o[f"kn_{i}"])
            v = qkv[:, g.q + d:].reshape(t, 1, d)
            q, k = _rope(q, cs), _rope(k, cs)
        with _scope("attn"):
            q_all = pair_all_gather(q, n)
            out, lse = cda.attend_cached(
                q_all, new_caches[i], draft_seq_lens, o["block_tables"], o["draft_qsl"],
                head_ranks=g.head_ranks, max_query_len=kq, sliding_window=g.window, sm_scale=d ** -0.5,
                dcp=g.dcp, rank=dcp_rank, uniform_blocks=True, raw=True, opt=frozenset({"pagemask", "pf3"}),
                interpret=interpret)
            if interpret:
                a = q
            else:
                a = pair_lse_merge.exchange_block(out, lse, meta, q, k, v, q_block=kq, sm_scale=d ** -0.5,
                                                  causal=False, cache_dtype=jnp.float8_e4m3fn)
        with _scope("w"):
            o_part = _mm(a.reshape(t, g.q), o[f"wo_{i}"])
        with _scope("ar"):
            o_sum = draft_all_reduce(o_part, n, interpret)
        with _scope("w"):
            h2, res = _add_norm(o_sum, res, o[f"nw_post_{i}"])
            dn = _mm(_act(_mm(h2, o[f"wgu_{i}"])), o[f"wd_{i}"])
        with _scope("ar"):
            hsum = draft_all_reduce(dn, n, interpret)
    with _scope("w"):
        hf, _ = _add_norm(hsum, res, o["nw_final"])
        if "lmh" in pk:
            logits = DS.dot_wk(hf[:rows], o["lm_head"], tn=1024, trans=True)
        else:
            logits = jnp.dot(hf[:rows], o["lm_head"].T, preferred_element_type=F32).astype(BF16)   # [R K, vs]
    with _scope("markov"):
        lg = logits.reshape(reqs, kq, g.vs)
        if interpret:
            drafts = jnp.argmax(lg, axis=-1).astype(I32)
        else:
            drafts = markov_argmax.markov_argmax(lg, anchor, o["mk_w1"], o["mk_w2p"], r.reshape(1),
                                                 (r * g.vs).reshape(1), n, g.vs, lanes=True)
    return drafts, new_caches, logits


def _attn_block(o, cache, qkv, cs, draft_seq_lens, meta, dcp_rank, g, t, i):
    from vllm_torchtpu.kernels.collectives import pair_lse_merge
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    d = g.d
    with _scope("glue"):
        q = gemma_norm(qkv[:, :g.q].reshape(t, g.hq, d), o[f"qn_{i}"])
        k = gemma_norm(qkv[:, g.q:g.q + d].reshape(t, 1, d), o[f"kn_{i}"])
        v = qkv[:, g.q + d:].reshape(t, 1, d)
        q, k = rope(q, cs), rope(k, cs)
    with _scope("attn"):
        q_all = pair_all_gather(q, g.n)
        out, lse = cda.attend_cached(
            q_all, cache, draft_seq_lens, o["block_tables"], o["draft_qsl"],
            head_ranks=g.head_ranks, max_query_len=g.k, sliding_window=g.window, sm_scale=d ** -0.5,
            dcp=g.dcp, rank=dcp_rank, uniform_blocks=True, raw=True, opt=frozenset({"pagemask", "pf3"}))
        a = pair_lse_merge.exchange_block(out, lse, meta, q, k, v, q_block=g.k, sm_scale=d ** -0.5,
                                          causal=False, cache_dtype=jnp.float8_e4m3fn)
    return a.reshape(t, g.q)


def _draft_layers_seg(o, caches, emb, cs, draft_seq_lens, anchor, meta, dcp_rank, g, t, rows, reqs, pretiled=False):
    """F1 v0: the draft layers as 1 + L draft_stage.seg_call segments (weights streamed in-kernel), attention between
    them as served. emb = the pre-AR draft input [t, h]."""
    from vllm_torchtpu.kernels.collectives import markov_argmax
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
    mp = -(-t // 16) * 16
    pad = lambda x: jnp.pad(x, ((0, mp - x.shape[0]), (0, 0))) if x.shape[0] != mp else x
    ar_mode = "flat" if t <= 16 else "hier_full"
    try:
        tab = _ar_args(g.n, g.h)[5]
    except Exception:  # noqa: BLE001
        tab = None
    tab = np.zeros((16, g.n), np.int32) if tab is None else np.asarray(tab, np.int32)
    r = _rank()
    kw = dict(rows=mp, h=g.h, n=g.n, ar_mode=ar_mode, eps=EPS, swiglu=SWIGLU, rank=r, tab=tab)
    TN = dict(o=1024, gu=512, d=1024, qkv=256)
    # pretiled: the [K, N] weight buffer read as [N / tn, K, tn] (a free row-major reshape; the load-time layout a
    # served stage would store). Values differ from the [K, N] reading, so bits are meaningless: timing only.
    W = (lambda nm, w, key: o[key + "_t"]) if pretiled else (lambda nm, w, key: w)
    with _scope("seg"):
        res, qkv = DS.seg_call("pre", x_in=pad(emb), nw_in=o["nw_in_0"], wnext=W("qkv", o["wqkv_0"], "wqkv_0"), **kw)
    for i in range(g.layers):
        a = _attn_block(o, caches[i], qkv[:t], cs, draft_seq_lens, meta, dcp_rank, g, t, i)
        last = i == g.layers - 1
        with _scope("seg"):
            res, y = DS.seg_call(
                "mid", x_in=pad(a), res=res, nw_post=o[f"nw_post_{i}"],
                nw_in=o["nw_final"] if last else o[f"nw_in_{i + 1}"], wo=W("o", o[f"wo_{i}"], f"wo_{i}"), wgu=W("gu", o[f"wgu_{i}"], f"wgu_{i}"),
                wd=W("d", o[f"wd_{i}"], f"wd_{i}"),
                wnext=o["lm_head"] if last else W("qkv", o[f"wqkv_{i + 1}"], f"wqkv_{i + 1}"), next_trans=last,
                tn=dict(lmh=512), **kw)
        if not last:
            qkv = y
    logits = y[:rows]
    with _scope("markov"):
        lg = logits.reshape(reqs, g.k, g.vs)
        drafts = markov_argmax.markov_argmax(lg, anchor, o["mk_w1"], o["mk_w2p"], r.reshape(1),
                                             (r * g.vs).reshape(1), g.n, g.vs, lanes=True)
    return drafts, caches, logits


def _seg_common(g, t):
    mp = -(-t // 16) * 16
    ar_mode = "flat" if t <= 16 else "hier_full"
    try:
        tab = _ar_args(g.n, g.h)[5]
    except Exception:  # noqa: BLE001
        tab = None
    tab = np.zeros((16, g.n), np.int32) if tab is None else np.asarray(tab, np.int32)
    return mp, ar_mode, tab


def _draft_layers_seg2(o, caches, emb, cs, draft_seq_lens, anchor, meta, dcp_rank, g, t, rows, reqs):
    """F1 v1: 1 + L draft_stage.seg2_call segments, each streaming its pre-tiled weights (operands dsw_*) through one
    uniform VMEM ring; attention between segments as served. Weight values differ from the XLA draft's (random
    pre-tiled copies): timing only."""
    from vllm_torchtpu.kernels.collectives import markov_argmax
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
    mp, ar_mode, tab = _seg_common(g, t)
    pad = lambda x: jnp.pad(x, ((0, mp - x.shape[0]), (0, 0))) if x.shape[0] != mp else x
    r = _rank()
    kw = dict(rows=mp, h=g.h, q=g.q, ff=g.ff, n=g.n, ar_mode=ar_mode, eps=EPS, swiglu=SWIGLU, rank=r, tab=tab)
    with _scope("seg"):
        res, qkv = DS.seg2_call("pre", nnext=g.qkv, x_in=pad(emb), nw_in=o["nw_in_0"], wt=o["dsw_pre"], **kw)
    for i in range(g.layers):
        a = _attn_block(o, caches[i], qkv[:t], cs, draft_seq_lens, meta, dcp_rank, g, t, i)
        last = i == g.layers - 1
        with _scope("seg"):
            res, y = DS.seg2_call("mid", nnext=g.vs if last else g.qkv, x_in=pad(a), res=res,
                                  nw_post=o[f"nw_post_{i}"], nw_in=o["nw_final"] if last else o[f"nw_in_{i + 1}"],
                                  wt=o[f"dsw_{i}"], **kw)
        if not last:
            qkv = y
    logits = y[:rows]
    with _scope("markov"):
        lg = logits.reshape(reqs, g.k, g.vs)
        drafts = markov_argmax.markov_argmax(lg, anchor, o["mk_w1"], o["mk_w2p"], r.reshape(1),
                                             (r * g.vs).reshape(1), g.n, g.vs, lanes=True)
    return drafts, caches, logits


def _ctx_cos_sin(cs, g):
    half = g.rope_dim // 2
    c = jnp.concatenate([cs[:, :half], cs[:, :half]], 1).astype(F32)
    s_ = jnp.concatenate([cs[:, half:], cs[:, half:]], 1).astype(F32)
    return jnp.pad(c, ((0, 0), (0, g.d - g.rope_dim))), jnp.pad(s_, ((0, 0), (0, g.d - g.rope_dim)))


def _draft_full(o, caches, emb, cs, draft_seq_lens, anchor, meta, dcp_rank, g, t, rows, reqs, real=False, ctx=False):
    """F1 v2: the draft layers + lm_head as ONE draft_stage.full_call (attention in-kernel), markov after. Weights =
    the pre-tiled step stream dsf (random): timing + composition only."""
    from vllm_torchtpu.kernels.collectives import markov_argmax
    from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    mp, ar_mode, tab = _seg_common(g, t)
    pad = lambda x: jnp.pad(x, ((0, mp - x.shape[0]), (0, 0))) if x.shape[0] != mp else x
    r = _rank()
    with _scope("glue"):
        half = g.rope_dim // 2
        c = jnp.concatenate([cs[:, :half], cs[:, :half]], 1).astype(F32)
        s_ = jnp.concatenate([cs[:, half:], cs[:, half:]], 1).astype(F32)
        c = jnp.pad(c, ((0, 0), (0, g.d - g.rope_dim)))
        s_ = jnp.pad(s_, ((0, 0), (0, g.d - g.rope_dim)))
        scal, ncol = cda.window_scalars(draft_seq_lens, o["block_tables"], o["draft_qsl"], max_query_len=g.k,
                                        sliding_window=g.window, page_size=g.page, dcp=g.dcp,
                                        head_ranks=g.head_ranks, rank=dcp_rank)
        nw_in = jnp.stack([o[f"nw_in_{i}"] for i in range(g.layers)] + [o["nw_final"]])
        nw_post = jnp.stack([o[f"nw_post_{i}"] for i in range(g.layers)])
        qn = jnp.stack([o[f"qn_{i}"] for i in range(g.layers)])
        kn = jnp.stack([o[f"kn_{i}"] for i in range(g.layers)])
        L = range(g.layers)
        # real: the stream pre-tiled from the case's weights in-program (numerics check vs post_c16_draft; the
        # re-tiling costs time, so timing comes from "full")
        wt = DS.full_stream([o[f"wqkv_{i}"] for i in L], [o[f"wo_{i}"] for i in L], [o[f"wgu_{i}"] for i in L],
                            [o[f"wd_{i}"] for i in L], o["lm_head"]) if real else o["dsf"]
        cx = None
        if ctx:     # F2a: store_context_kv folded into the stage (ctx_plan tiles first)
            if real:
                wt = jnp.concatenate([DS.ctx_stream(o["wfc"], o["wkv"]), wt], 0)
            aux = jnp.concatenate([o["aux"][i] for i in range(g.aux)], axis=-1)
            cc, cs_ = _ctx_cos_sin(rope_rows(o["rope"], o["ctx_seq_lens"] - 8, 8, t), g)
            runs = DS.ctx_runs(o["ctx_seq_lens"], o["block_tables"], o["ctx_qsl"], t, caches[0].shape, dcp=g.dcp,
                               head_ranks=g.head_ranks, rank=dcp_rank)
            cx = dict(aux=aux, hn=o["nw_hidden"], ccos=cc, csin=cs_, runs=runs)
    with _scope("seg"):
        y = DS.full_call(t=t, rows=mp, h=g.h, hq=g.hq, d=g.d, ff=g.ff, vs=g.vs, n=g.n, layers=g.layers,
                         ar_mode=ar_mode, eps=EPS, swiglu=SWIGLU, rd=g.rope_dim, emb=pad(emb), cos2=c[:t], sin2=s_[:t],
                         nw_in=nw_in, nw_post=nw_post, qn=qn, kn=kn, wt=wt, caches=caches, meta=meta,
                         scalars=scal, num_cols=ncol, window=g.window, sm_scale=g.d ** -0.5, rank=r, tab=tab, ctx=cx)
    logits = y[:rows]
    with _scope("markov"):
        lg = logits.reshape(reqs, g.k, g.vs)
        drafts = markov_argmax.markov_argmax(lg, anchor, o["mk_w1"], o["mk_w2p"], r.reshape(1),
                                             (r * g.vs).reshape(1), g.n, g.vs, lanes=True)
    return drafts, caches, logits


def small_programs(o, nxt, drafts, g: Geom, t):
    """pad / idx / sub / strided: the next step's token handoff (copies of their few int ops)."""
    with _scope("glue"):
        rb = g.bonus_rows
        src = jnp.pad(drafts.astype(I32), ((0, rb - drafts.shape[0]), (1, 0)))            # pad
        src = src.at[:, 0].set(nxt[:, 0])
        idx = jnp.take(src.reshape(-1), o["handoff_idx"], axis=0)                          # idx
        rej = (g.k - jnp.sum((nxt[:, 1:] >= 0).astype(I32), axis=1)).astype(I32)          # sub
        out = (idx[: t].reshape(t) + 0) * 1                                                # strided copy
    return out, rej


# ---- operands --------------------------------------------------------------------------------------------------------

def _tables(g: Geom, rows):
    rng = np.random.default_rng(7)
    return rng.integers(0, g.pages, size=(rows, g.pages_per_seq)).astype(np.int32)


def operands(t, cfg, g: Geom):
    O = C.Operand
    nl, reqs = g.layers, t // 8
    rb, kk = g.bonus_rows, g.k + 1
    ctx = np.full((reqs,), g.ctx, np.int32)
    # draft attention: R requests, K query tokens each (uniform blocks), cached length ctx
    # ctx-KV write: the step's T target tokens (8 per request), seq_lens include them
    rng = np.random.default_rng(3)
    seg = np.repeat(np.arange(reqs), kk).astype(np.int32)
    grp = np.tile(np.arange(kk), reqs).astype(np.int32)
    rbs, rvs = (1, t // g.n) if t >= 16 else (rb, t)
    ops = [
        O("link", (1, 128), F32, True, C.normal(1.0)),  # chain dependency (carried)
        O("samp_bonus", (rbs, g.vocab), BF16, False, C.normal(2.0)),   # post_c16_samp standalone inputs
        O("samp_target", (rvs, g.vocab), BF16, False, C.normal(2.0)),
        # head
        O("hidden", (t, g.h), BF16, False, C.normal(1.0)),
        O("logits_idx", (t,), I32, False, np.arange(t, dtype=np.int32)),
        O("w8", (g.vs, g.h), E4M3, True, C.normal(0.5), weight=True),
        O("s8", (1, g.vs), F32, True, C.const(2.0 ** -6)),
        O("bonus_idx", (rb,), I32, False, (np.arange(rb) * 8 + 7).clip(0, t - 1).astype(np.int32)),
        O("target_idx", (t,), I32, False, np.arange(t, dtype=np.int32)),
        # sampler
        O("counter", (1,), I32, True, np.array([12345], np.int32)),  # carried: per-rank (same value)
        O("temps", (rb,), F32, False, np.array([1.0, 0.7, 1.0, 1.3, 1.0, 0.8, 1.0, 1.2], np.float32)),
        O("top_p", (rb,), F32, False, np.array([0.95, 0.8, 0.9, 0.9, 0.95, 0.7, 0.95, 0.99], np.float32)),
        O("draft_ids", (t,), I32, False, rng.integers(0, g.vocab, t).astype(np.int32)),
        O("segment_ids", (t,), I32, False, seg),
        O("group_indices", (t,), I32, False, grp),
        O("rates", (g.k,), F32, False, np.linspace(0.9, 0.5, g.k).astype(np.float32)),
        # ctx-KV
        O("aux", (g.aux, t, g.h), BF16, False, C.normal(1.0)),
        O("wfc", (g.aux * g.h, g.fc), BF16, True, C.normal((g.aux * g.h) ** -0.5), weight=True),
        O("nw_hidden", (g.h,), F32, False, C.normal(0.05, 1.0)),
        O("wkv", (g.h, g.kvw), BF16, True, C.normal(g.h ** -0.5), weight=True),
        O("rope", (g.max_pos, g.rope_dim), BF16, False, C.uniform(-1.0, 1.0)),
        O("ctx_seq_lens", (reqs,), I32, False, ctx),
        O("ctx_qsl", (reqs + 1,), I32, False, (np.arange(reqs + 1) * 8).astype(np.int32)),
        O("block_tables", (reqs, g.pages_per_seq), I32, False, _tables(g, reqs)),
        # draft
        O("emb", (g.vs, g.h), BF16, True, C.normal(0.02), weight=True),
        O("mask_id", (1,), I32, False, np.array([200000], np.int32)),
        O("num_reqs", (1,), I32, False, np.array([reqs], np.int32)),
        O("draft_lengths", (reqs,), I32, False, np.full((reqs,), g.k, np.int32)),
        O("draft_qsl", (reqs + 1,), I32, False, (np.arange(reqs + 1) * g.k).astype(np.int32)),
        O("nw_final", (g.h,), F32, False, C.normal(0.05, 1.0)),
        O("lm_head", (g.vs, g.h), BF16, True, C.normal(g.h ** -0.5), weight=True),
        O("mk_w1", (g.vocab, g.markov_r), BF16, False, C.normal(0.05), weight=True),
        O("mk_w2p", (g.vp, g.markov_r), BF16, True, C.normal(0.05), weight=True),
        O("next_ids", (reqs, kk), I32, False, rng.integers(0, g.vocab, (reqs, kk)).astype(np.int32)),
        O("handoff_idx", (t,), I32, False, np.arange(t, dtype=np.int32)),
    ]
    for i in range(nl):
        ops += [
            O(f"nw_in_{i}", (g.h,), F32, False, C.normal(0.05, 1.0)),
            O(f"nw_post_{i}", (g.h,), F32, False, C.normal(0.05, 1.0)),
            O(f"qn_{i}", (g.d,), F32, False, C.normal(0.05, 1.0)),
            O(f"kn_{i}", (g.d,), F32, False, C.normal(0.05, 1.0)),
            O(f"wqkv_{i}", (g.h, g.qkv), BF16, True, C.normal(g.h ** -0.5), weight=True),
            O(f"wo_{i}", (g.q, g.h), BF16, True, C.normal(g.q ** -0.5), weight=True),
            O(f"wgu_{i}", (g.h, 2 * g.ff), BF16, True, C.normal(g.h ** -0.5), weight=True),
            O(f"wd_{i}", (g.ff, g.h), BF16, True, C.normal(g.ff ** -0.5), weight=True),
            O(f"cache_{i}", (g.pages, g.page, 1, 4, g.d), jnp.float8_e4m3fn, True, C.normal(0.5), donate=True),
        ]
    return ops


def _geom(cfg):
    if cfg.interpret:  # CPU interpret smoke: the served shapes are too large; trace-only use is via aot_sweep
        raise NotImplementedError("post_c16 runs at served shapes only (TPU, or aot_sweep deviceless)")
    return Geom(n=cfg.n)


_PROGRAMS = ("head", "samp", "ctxkv", "draft", "small")


def _case(name, t, cfg, progs, barrier=True, pk=frozenset()):
    g = _geom(cfg)
    assert t % 8 == 0 and 8 <= t <= 64, t
    ops = operands(t, cfg, g)
    nl = g.layers
    if "full" in pk:   # v2 pre-tiled step stream (+ F2a ctx tiles first with "x")
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
        nt = DS.full_tiles(layers=nl, h=g.h, q=g.q, ff=g.ff, qkv=g.qkv, vs=g.vs)
        if "x" in pk:
            nt += DS.ctx_tiles(h=g.h, kfc=g.aux * g.h, nfc=g.fc, layers=nl, d=g.d)
        ops.append(C.Operand("dsf", (nt, DS.SLOT_K, DS.SLOT_N), BF16, True, C.normal(g.h ** -0.5), weight=True))
    if "seg2" in pk:   # v1 pre-tiled segment streams [tiles, 6144, 512]
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
        sk, sn = DS.SLOT_K, DS.SLOT_N
        ops.append(C.Operand("dsw_pre", (DS.seg_tiles("pre", h=g.h, q=g.q, ff=g.ff, nnext=g.qkv), sk, sn), BF16,
                             True, C.normal(g.h ** -0.5), weight=True))
        for i in range(nl):
            nx = g.vs if i == nl - 1 else g.qkv
            ops.append(C.Operand(f"dsw_{i}", (DS.seg_tiles("mid", h=g.h, q=g.q, ff=g.ff, nnext=nx), sk, sn), BF16,
                                 True, C.normal(g.h ** -0.5), weight=True))
    if "segT" in pk:   # pre-tiled copies [N / tn, K, tn] of the layer weights (load-time layout of a served stage)
        tn = dict(wqkv=256, wo=1024, wgu=512, wd=1024)
        for op in list(ops):
            base = op.name.rsplit("_", 1)[0]
            if base in tn:
                k, nn = op.shape
                ops.append(C.Operand(op.name + "_t", (nn // tn[base], k, tn[base]), op.dtype, True,
                                     C.normal(k ** -0.5), weight=True))

    def fn(o):
        out = {}
        bar = (lambda *xs: lax.optimization_barrier(xs)) if barrier else (lambda *xs: xs)
        caches = [o[f"cache_{i}"] for i in range(nl)]
        z = o["link"][0, 0] * 0.0          # every program input depends on the previous call's link
        bonus = target = nxt = None
        last = [z]
        if "head" in progs:
            bonus, target = head_program(o, o["hidden"] + z.astype(BF16), g, t, cfg.interpret)
            out["bonus_logits"], out["target_logits"] = bonus, target
            last = [bonus[0, 0].astype(F32), target[0, 0].astype(F32)]
        if "samp" in progs:
            if bonus is None:
                bonus, target = o["samp_bonus"] + z.astype(BF16), o["samp_target"] + z.astype(BF16)
            nxt, counter = samp_program(o, bonus, target, g, t, cfg.interpret)
            out["next_tokens"], out["counter"] = nxt, counter
            last = [nxt[0, 0].astype(F32)]
        if "ctxkv" in progs:
            aux = o["aux"] + z.astype(BF16)
            if nxt is not None:
                nxt, aux, *caches = bar(nxt, aux, *caches)
            caches = list(ctxkv_program(o, aux, g, t, cfg.interpret))
            last = [caches[-1].reshape(-1)[0].astype(F32)]
        if "draft" in progs:
            ids = o["next_ids"] if nxt is None else nxt[: t // 8]
            zz = z + sum(x * 0.0 for x in last)
            if "x" in pk:   # the stage writes the caches in place: keep them off the barrier (else XLA copies them)
                ids, zz = bar(ids, zz)
            else:
                ids, zz, *caches = bar(ids, zz, *caches)
            drafts, caches, dlog = draft_program(o, caches, ids, zz, g, t, cfg.interpret, pk)
            out["drafts"], out["draft_logits"] = drafts, dlog
            last = [drafts[0, 0].astype(F32)]
        if "small" in progs:
            d_ = out.get("drafts", o["next_ids"][:, 1:] + z.astype(I32))
            n_ = nxt if nxt is not None else jnp.tile(o["next_ids"][:1], (g.bonus_rows, 1)) + z.astype(I32)
            d_, n_ = bar(d_, n_)
            out["handoff"], out["num_rejected"] = small_programs(o, n_, d_, g, t)
            last = [out["handoff"][0].astype(F32)]
        if "ctxkv" in progs or "draft" in progs:
            for i in range(nl):
                out[f"cache_{i}"] = caches[i]
        out["link"] = o["link"] + sum(x * 0.0 for x in last)
        return out

    outs, carry = ["link"], {"link": "link"}
    if "head" in progs:
        outs += ["bonus_logits", "target_logits"]
    if "samp" in progs:
        outs += ["next_tokens", "counter"]
        carry["counter"] = "counter"
    if "draft" in progs:
        outs += ["drafts", "draft_logits"]
    if "small" in progs:
        outs += ["handoff", "num_rejected"]
    if "ctxkv" in progs or "draft" in progs:
        outs += [f"cache_{i}" for i in range(nl)]
        carry.update({f"cache_{i}": f"cache_{i}" for i in range(nl)})
    else:
        for op in ops:
            op.donate = False
    compare = tuple(x for x in outs if not x.startswith("cache_") and x != "link")
    return C.Case(name, t, cfg, ops, fn, tuple(outs), carry, compare=compare, family="post_c16",
                  meta=dict(progs="+".join(progs), split=t >= 16, barrier=barrier, pk="+".join(sorted(pk))))


def post_c16(t, cfg):
    return _case("post_c16", t, cfg, _PROGRAMS)


def post_c16_ovl(t, cfg):
    return _case("post_c16_ovl", t, cfg, _PROGRAMS, barrier=False)


def post_c16_head(t, cfg):
    return _case("post_c16_head", t, cfg, ("head",))


def post_c16_samp(t, cfg):
    return _case("post_c16_samp", t, cfg, ("samp",))


def post_c16_ctxkv(t, cfg):
    return _case("post_c16_ctxkv", t, cfg, ("ctxkv",))


def post_c16_draft(t, cfg):
    return _case("post_c16_draft", t, cfg, ("draft",))


def post_c16_small(t, cfg):
    return _case("post_c16_small", t, cfg, ("small",))


# ---- F1 probe: the XLA draft with Pallas pieces (draft_stage), pair each with post_c16_draft ----

def _dpk(*pieces):
    def f(t, cfg):
        return _case("post_c16_dpk_" + "_".join(pieces), t, cfg, ("draft",), pk=frozenset(pieces))
    f.__name__ = "post_c16_dpk_" + "_".join(pieces)
    return f


post_c16_dpk_mm = _dpk("mm")
post_c16_dpk_lmh = _dpk("lmh")
post_c16_dpk_norm = _dpk("norm")
post_c16_dpk_qkn = _dpk("qkn")
post_c16_dpk_rope = _dpk("rope")
post_c16_dpk_act = _dpk("act")
post_c16_dpk_act16 = _dpk("act16")
post_c16_dpk_all = _dpk("mm", "lmh", "norm", "qkn", "rope", "act")
post_c16_dseg = _dpk("seg")
post_c16_dsegT = _dpk("segT")
post_c16_dseg2 = _dpk("seg2")
post_c16_dfull = _dpk("full")


# ---- F2a: ctx-KV folded into the v2 stage; pair post_c16_cdfull (served ctxkv + F1 stage) with post_c16_dfullx ----

def post_c16_cdfull(t, cfg):
    return _case("post_c16_cdfull", t, cfg, ("ctxkv", "draft"), pk=frozenset({"full"}))


def post_c16_dfullx(t, cfg):
    return _case("post_c16_dfullx", t, cfg, ("draft",), pk=frozenset({"full", "x"}))


def post_c16_cdfullc(t, cfg):
    return _case("post_c16_cdfullc", t, cfg, ("ctxkv", "draft"), pk=frozenset({"fullc"}))


def post_c16_dfullxc(t, cfg):
    return _case("post_c16_dfullxc", t, cfg, ("draft",), pk=frozenset({"fullc", "x"}))
post_c16_dfullc = _dpk("fullc")
