# SPDX-License-Identifier: Apache-2.0
"""MKB dense segment (layers 0-2): the post-attention half of a dense MiniMax-M3 decode layer as stage bodies.

Served per rank at decode T <= 96 (moe.py MiniMaxM3MLP, quant.py split-e4m3 path, ir_ops fused_add_rms_norm):
  o_proj AR -> residual add rounded to bf16 + RMSNorm in f32 (x * rsqrt(mean(x^2) + eps) * w, w = hoisted f32 1+w)
  -> gate_up = split_e4m3(x, w1 e4m3[H, 2I], s1)  -> SwiGLU-OAI with clamp (bf16 torch ops)
  -> down = split_e4m3(h, w2 e4m3[I, H], s2) -> down AR.
split_e4m3 (fp8_split.split_e4m3_matmul): per row s = 2^ceil(log2(amax / 448)), hi = e4m3(x / s), lo = e4m3((x / s - hi)
* 16), y = [hi; lo] @ w (f32 acc), out = bf16((y_hi + y_lo / 16) * s) * bf16(w_scale).

Bodies here take VMEM refs (stage.run stages stacked HBM weights `ref.at[l]` into VMEM). The weight dot runs in
column tiles of the full K (each output column is the same full-K contraction as one dot over all columns), so a
tile needs only [K, tn] e4m3 in VMEM at once. Whether each body is bitwise to the served XLA ops is checked on TPU
(mkb dense probe); the CPU interpreter only checks the composition.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32, BF16, E4M3 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
_E4M3_MAX = 448.0
_SPLIT_LO = 16.0  # fp8_split._SPLIT_LO


# ---- references: the served math in plain JAX (what the XLA graph computes) ----

def ref_add_norm(xa, res, w, eps):
    """ir_ops.fused_add_rms_norm (tpu provider): (normed bf16, new residual bf16)."""
    r = (xa.astype(F32) + res.astype(F32)).astype(xa.dtype)
    r32 = r.astype(F32)
    var = jnp.mean(r32 * r32, axis=-1, keepdims=True)
    return (r32 * jax.lax.rsqrt(var + eps) * w.astype(F32)).astype(xa.dtype), r


def ref_act(y, limit, alpha, beta):
    """SiluAndMulWithClamp.forward_native in y's dtype."""
    d = y.shape[-1] // 2
    gate = jnp.minimum(y[..., :d], jnp.asarray(limit, y.dtype))
    up = jnp.clip(y[..., d:], jnp.asarray(-limit, y.dtype), jnp.asarray(limit, y.dtype))
    return gate * jax.nn.sigmoid(jnp.asarray(alpha, y.dtype) * gate) * (up + jnp.asarray(beta, y.dtype))


def ref_mlp(x, w1, s1, w2, s2, limit, alpha, beta):
    from vllm_torchtpu.models.minimax_m3 import fp8_split

    y = fp8_split.split_e4m3_matmul(x, w1, s1)
    return fp8_split.split_e4m3_matmul(ref_act(y, limit, alpha, beta), w2, s2)


# ---- in-kernel bodies ----

def _row_scale(x32):
    amax = jnp.max(jnp.abs(x32), axis=-1, keepdims=True)
    amax = jnp.where(amax > 0, amax, 1.0)
    return jnp.exp2(jnp.ceil(jnp.log2(amax / _E4M3_MAX)))


def _terms(x32, s):
    """[hi; lo] e4m3 [2R, K] of f32 rows x32 with row scales s, as fp8_split.split_e4m3_terms."""
    xs = x32 / s
    hi = xs.astype(E4M3)
    lo = ((xs - hi.astype(F32)) * _SPLIT_LO).astype(E4M3)
    return jnp.concatenate([hi, lo], axis=0)


def split_dot_tiles(x_bf16, w_ref, ws_ref, out_ref, *, tn, wait=None, tbl=None):
    """out_ref[:, j*tn:(j+1)*tn] = split_e4m3(x, w, ws) per column tile; x [R, K] bf16 value, w_ref [K, N] e4m3,
    ws_ref [1, N] bf16 (or f32 holding bf16 values), out_ref [R, N] bf16 (all VMEM). wait(j), if given, runs before
    tile j's dot (the parent waits that tile's weight DMA; same math). tbl: oproj_stage.scale_table() [1, 768]
    (a VMEM ref): the row scale as the SERVED XLA computes it (XLA:TPU's exp2 / ceil(log2) are inexact for some
    exponents, Mosaic's are exact: in-kernel jnp.exp2 differs from served on ~6% of row abs-max values, WS3);
    None = the jnp ops (bitwise on the CPU interpreter only)."""
    rows = x_bf16.shape[0]
    x32 = x_bf16.astype(F32)  # an f32 x (excess-precision boundary) passes through unrounded
    if tbl is None:
        s = _row_scale(x32)
    else:
        from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
        s = oproj_stage.row_scale_table(jnp.max(jnp.abs(x32), axis=-1, keepdims=True),
                                        tbl[...])
    terms = _terms(x32, s)
    n = out_ref.shape[1]
    for j in range(n // tn):
        if wait is not None:
            wait(j)
        c = slice(j * tn, (j + 1) * tn)
        y = jnp.dot(terms, w_ref[:, c], preferred_element_type=F32)
        o = (y[:rows] + y[rows:] * (1.0 / _SPLIT_LO)) * s
        out_ref[:, c] = o.astype(BF16) * ws_ref[:, c].astype(BF16)


def act_bf16(y, limit, alpha, beta, f32_out=False):
    """SiluAndMulWithClamp in bf16, one rounding per op of the lowered graph (sigmoid = 1 / (1 + exp(-v)), as XLA
    expands jax.nn.sigmoid / logistic on bf16)."""
    d = y.shape[-1] // 2
    f = lambda v: v.astype(F32)
    rnd = lambda v: v.astype(BF16)
    c = lambda v: rnd(jnp.float32(v))
    gate = jnp.minimum(y[:, :d], c(limit))
    up = jnp.clip(y[:, d:], c(-limit), c(limit))
    t = rnd(f(c(alpha)) * f(gate))
    e = rnd(jnp.exp(f(rnd(-f(t)))))
    sg = rnd(1.0 / f(rnd(1.0 + f(e))))
    gs = rnd(f(gate) * f(sg))
    ub = rnd(f(up) + f(c(beta)))
    out = f(gs) * f(ub)
    return out if f32_out else rnd(out)


def act_logistic(y, limit, alpha, beta, f32_out=False):
    """SiluAndMulWithClamp in bf16 per op, the sigmoid as one f32 logistic of the bf16 product rounded once (5a probe
    v4 j-11f22ccd 'act_d': the closest in-kernel form to the served torch op on TPU7x, 173 / 24576 elements off at
    T16; not bitwise)."""
    d = y.shape[-1] // 2
    f = lambda v: v.astype(F32)
    rnd = lambda v: v.astype(BF16)
    c = lambda v: rnd(jnp.float32(v))
    gate = jnp.minimum(y[:, :d], c(limit))
    up = jnp.clip(y[:, d:], c(-limit), c(limit))
    t = rnd(f(c(alpha)) * f(gate))
    sg = rnd(jax.nn.sigmoid(f(t)))
    out = f(rnd(f(gate) * f(sg))) * f(rnd(f(up) + f(c(beta))))
    return out if f32_out else rnd(out)


def act_native(y, limit, alpha, beta, f32_out=False):
    """ref_act's native bf16 ops in-kernel (5a 'act_f')."""
    out = ref_act(y, limit, alpha, beta)
    return out.astype(F32) if f32_out else out


# Activation forms of the dense MLP (layer.LayerGeom.dense_act): which one is the served TPU bits is the D3 TPU
# bitwise item (5a probe v4: none of them is bitwise to the served torch op yet; "logistic" is the closest).
ACTS = {"bf16": act_bf16, "logistic": act_logistic, "native": act_native}


def served_ar_mode(rows, h=6144, n=8, env=None):
    """The served TP all-reduce protocol of a [rows, h] bf16 decode all-reduce under the current env
    (distributed/pallas_all_reduce._body, c16 dash: HIER_ROWS 64, HIER_MIN_ROWS 24, HIER_MODE full, RH_MIN_ROWS 64,
    MAX_BYTES 589824): "hier_full" / "hier_ag" (tp_all_reduce_hier), "flat" (tp_all_reduce); raises for the
    protocols MKB has no in-kernel form of (rh, qar, psum). env: a mapping read instead of os.environ."""
    import os

    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    src = os.environ if env is None else env
    env = lambda k, d=0: int(src.get(k, d) or d)  # noqa: E731
    rh_min = env("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS")
    if env("TPU_TP_QAR_MIN_TOKENS") and rows >= env("TPU_TP_QAR_MIN_TOKENS"):
        raise NotImplementedError(f"served AR at {rows} rows is qar")
    if 0 < rh_min <= rows and n == 8:
        raise NotImplementedError(f"served AR at {rows} rows is rh")
    if not 0 < flat.view_bytes(rows, h, n) <= env("TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES"):
        raise NotImplementedError(f"served AR at {rows} rows is psum")
    hier_rows, hier_min = env("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS"), env("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS")
    if n == 8 and 0 < rows <= hier_rows and rows >= hier_min:
        _, m, w = flat.view_shape(rows, h, n)
        direct = env("TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS")
        ok = hier.supported(rows, h) if flat.direct_ok(rows, h, n, direct) else hier.supported(m, w)
        if ok:
            return "hier_full" if src.get("TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE", "ag") == "full" else "hier_ag"
    return "flat"


def add_norm_body(xa_ref, res_ref, nw_ref, out_ref, resout_ref, *, eps):
    """out_ref bf16, or f32 to keep the normed rows unrounded for the next split (XLA excess precision)."""
    """Residual add rounded to bf16, then f32 RMSNorm times the hoisted f32 weight. nw_ref [1, H] f32."""
    r = (xa_ref[...].astype(F32) + res_ref[...].astype(F32)).astype(BF16)
    resout_ref[...] = r
    r32 = r.astype(F32)
    var = jnp.mean(r32 * r32, axis=-1, keepdims=True)
    out_ref[...] = (r32 * jax.lax.rsqrt(var + eps) * nw_ref[...]).astype(out_ref.dtype)


def mlp_body(x_ref, w1_ref, s1_ref, w2_ref, s2_ref, out_ref, y_ref, h_ref, *, limit, alpha, beta, tn1, tn2):
    """h_ref bf16 = act rounded to bf16 (op by op); h_ref f32 = act's last product kept in f32 into the down split,
    as XLA's excess precision does when it fuses the activation into the split's f32 upcast."""
    """gate_up split-e4m3 -> SwiGLU-OAI -> down split-e4m3. x_ref [R, H] bf16; y_ref [R, 2I] / h_ref [R, I] bf16
    scratch."""
    split_dot_tiles(x_ref[...], w1_ref, s1_ref, y_ref, tn=tn1)
    h_ref[...] = act_bf16(y_ref[...], limit, alpha, beta, f32_out=h_ref.dtype == F32)
    split_dot_tiles(h_ref[...], w2_ref, s2_ref, out_ref, tn=tn2)


# ---- standalone calls (probe / tests / AOT) ----

def add_norm(xa, res, nw, *, eps, interpret=False):
    r, h = xa.shape
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(add_norm_body, eps=float(eps)),
        out_shape=(jax.ShapeDtypeStruct((r, h), BF16), jax.ShapeDtypeStruct((r, h), BF16)),
        in_specs=[vm, vm, vm], out_specs=(vm, vm), interpret=interpret,
        name=f"mkb_dense_add_norm-r{r}",
    )(xa, res, nw.reshape(1, h).astype(F32))


def mlp(x, w1, s1, w2, s2, *, limit, alpha, beta, tn1=512, tn2=512, xp_act=False, interpret=False):
    r, h = x.shape
    n1, n2 = w1.shape[1], w2.shape[1]
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    need = r * h * 2 * 3 + w1.size + w2.size + r * n1 * 2 * 2 + 2 * r * max(h, n1 // 2) * 12 + (8 << 20)
    return pl.pallas_call(
        functools.partial(mlp_body, limit=float(limit), alpha=float(alpha), beta=float(beta), tn1=tn1, tn2=tn2),
        out_shape=jax.ShapeDtypeStruct((r, n2), BF16),
        in_specs=[vm] * 5, out_specs=vm,
        scratch_shapes=[pltpu.VMEM((r, n1), BF16), pltpu.VMEM((r, n1 // 2), F32 if xp_act else BF16)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=min(int(need), 60 << 20)),
        interpret=interpret, name=f"mkb_dense_mlp-r{r}",
    )(x, w1, s1.reshape(1, n1).astype(BF16), w2, s2.reshape(1, n2).astype(BF16))


# ---- the segment: L dense layers' post-attention halves in one gridless call ----

def ar_parts(mp: int, h: int, n: int, mode: str):
    """The served TP all-reduce body for [mp, h] bf16 rows on the parent's own layout (each element summed in the
    served order, so the bits are those of the served call at any row padding). mode: "flat" (tp_all_reduce),
    "hier_ag" / "hier_full" (tp_all_reduce_hier)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    if mode == "flat":
        return flat.parts(n, mp, h)
    return hier.parts(mp, h, mode == "hier_full")


def _dense_parent(rank_ref, tab_ref, xa, res0, nw, w1, s1, w2, s2, out, resout, res_v, x_v, n_v, m_v, *, nl,
                  arp, hier_ar, eps, limit, alpha, beta, tn1, tn2, n1, xp_act):
    lead = (rank_ref, tab_ref) if hier_ar else (rank_ref,)
    rows = res_v.shape[0]

    def copy(src, dst):
        def f(sem):
            c = pltpu.make_async_copy(src, dst, sem.at[0])
            c.start()
            c.wait()
        pl.run_scoped(f, pltpu.SemaphoreType.DMA((1,)))

    copy(res0, res_v)

    def layer(l, carry):
        from vllm_torchtpu.kernels.experimental.mkb import stage

        stage.run(arp.kern, [stage.ToVmem(xa.at[l])], [x_v], arp.scratch, lead=lead)
        stage.run(functools.partial(add_norm_body, eps=eps), [x_v, res_v, stage.ToVmem(nw.at[l])], [n_v, res_v], [])
        stage.run(functools.partial(mlp_body, limit=limit, alpha=alpha, beta=beta, tn1=tn1, tn2=tn2),
                  [n_v, stage.ToVmem(w1.at[l]), stage.ToVmem(s1.at[l]), stage.ToVmem(w2.at[l]),
                   stage.ToVmem(s2.at[l])],
                  [m_v], [pltpu.VMEM((rows, n1), BF16), pltpu.VMEM((rows, n1 // 2), F32 if xp_act else BF16)])
        stage.run(arp.kern, [m_v], [stage.ToVmem(out.at[l])], arp.scratch, lead=lead)
        return carry

    jax.lax.fori_loop(0, nl, layer, 0)
    copy(res_v, resout)


def dense_loop(xa, residual, norm_w, w1, s1, w2, s2, rank, tab=None, *, n, ar="flat", eps, limit, alpha, beta,
               tn1=512, tn2=512, xp_norm=False, xp_act=False, interpret=False):
    """Per rank under shard_map over the 1-D TP mesh. xa [L, T, H] bf16: the dense layers' o_proj partials (pre-AR),
    residual [T, H] bf16, norm_w [L, H] f32 (hoisted 1+w post-attention norm), w1 [L, H, 2I] e4m3, s1 [L, 2I] bf16,
    w2 [L, I, H] e4m3, s2 [L, H] bf16, rank i32[1] mesh index, tab the tp_all_reduce_hier layout table (hier modes).
    Per layer: AR(xa[l]) -> residual add + norm -> split-e4m3 MLP -> AR. Returns (out [L, T, H], residual).
    xp_norm / xp_act: keep the normed rows / the activation's last product in f32 into the next split (the rounding
    XLA's excess precision drops when it fuses across that boundary); which matches serving is a TPU question."""
    nl, t, h = xa.shape
    n1 = w1.shape[2]
    mp = -(-t // 16) * 16
    if mp != t:
        xa = jnp.pad(xa, ((0, 0), (0, mp - t), (0, 0)))
        residual = jnp.pad(residual, ((0, mp - t), (0, 0)))
    arp = ar_parts(mp, h, n, ar)
    hier_ar = ar != "flat"
    if tab is None:
        tab = jnp.zeros((16, n), jnp.int32)
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    ops = (xa, residual, norm_w.reshape(nl, 1, h).astype(F32), w1, s1.reshape(nl, 1, n1).astype(BF16), w2,
           s2.reshape(nl, 1, h).astype(BF16))
    wbytes = (w1.size + w2.size) // nl
    vmem = int(min(wbytes + 4 * mp * (h + n1) * 2 + arp.vmem_bytes + (16 << 20), 62 << 20))
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    out, resout = pl.pallas_call(
        functools.partial(_dense_parent, nl=nl, arp=arp, hier_ar=hier_ar, eps=float(eps), limit=float(limit),
                          alpha=float(alpha), beta=float(beta), tn1=tn1, tn2=tn2, n1=n1, xp_act=bool(xp_act)),
        **extra,
        out_shape=(jax.ShapeDtypeStruct((nl, mp, h), BF16), jax.ShapeDtypeStruct((mp, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, grid=(1,),
            in_specs=[anyspec] * len(ops), out_specs=(anyspec, anyspec),
            scratch_shapes=[pltpu.VMEM((mp, h), BF16), pltpu.VMEM((mp, h), BF16),
                            pltpu.VMEM((mp, h), F32 if xp_norm else BF16), pltpu.VMEM((mp, h), BF16)]),
        compiler_params=pltpu.CompilerParams(collective_id=arp.collective_id, vmem_limit_bytes=vmem),
        name=f"mkb_dense_loop-l{nl}-m{mp}-{ar}",
    )(rank.reshape(1).astype(jnp.int32), jnp.asarray(tab, jnp.int32), *ops)
    return out[:, :t], resout[:t]
