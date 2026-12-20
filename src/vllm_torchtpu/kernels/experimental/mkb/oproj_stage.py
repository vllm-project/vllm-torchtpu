# SPDX-License-Identifier: Apache-2.0
"""MKB o_proj stage: the decode split-e4m3 o_proj (bf16 x [T, K] times e4m3 w [K, N], per-channel power-of-two
w_scale) as a ref-level body for the MKB parent kernel.

Served op at decode (TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS=96, FP8_SPLIT_BF16 / QKV_VMEM off, W8A8 off):
quant.py:431 `_split_e4m3` = fp8_split.split_e4m3_matmul (fp8_split.py:76), all XLA:
  x2 = f32(x); s = exp2(ceil(log2(max(amax_row, else 1) / 448)))      (_row_scale :38)
  hi = e4m3(x2 / s); lo = e4m3((x2 / s - f32(hi)) * 16)                 (split_e4m3_terms :44)
  y = dot([hi; lo], w, f32)                                             (:94)
  out = bf16((y_hi + y_lo * (1/16)) * s) * bf16(w_scale)                (_combine :111)
At c16 the shapes are x [T, 1024] (8 heads x 128, the fused attention output), w [1024, 6144], w_scale f32 [6144].

The body follows e4m3_dot._kernel (the in-VMEM Pallas twin used for qkv): the [hi; lo] terms are formed from the
stacked f32 rows and cast once, then one fp8 x fp8 MXU dot with f32 accumulation over the full K, then the combine.
Row scale (the only part that is not bitwise by construction; TPU jobs j-41175939 / j-5f97fce2 / WS3 report):
the dot and the combine match XLA bit for bit on TPU, but the served XLA _row_scale is NOT the exact power of two:
TPU XLA's exp2 is inexact for some integer n (n = +-13, +-15, +-26, +-27, +-30, +-31, +-49, ... ; s = 2^n (1 +- ~1e-6))
and its ceil(log2(.)) is off by one for a few amax with mantissa 1.75, so ~6% (3681 of 58625) of the bf16 abs-max values in
[2^-100, 2^100] get a non-pow2 (or 2x) s, and so different hi / lo terms. Modes (static `scale`):
- "table" (default, bitwise): s = tbl[3 E + r] for amax = m 2^E, r = 0 / 1 / 2 for m < / == / > 1.75, from
  `scale_table()` = the served XLA _row_scale of one representative amax per (E, r), computed ONCE on the device
  from a runtime input (load time; never inside a jit where XLA could constant-fold it with the host exp2).
  The lookup is a one-hot select over the 768 entries (exact). Extra operand: tbl f32 [1, 768] (layer-invariant).
- "pow2": the exact smallest power of two >= amax / 448 from the f32 bits. Differs from served on rows whose amax
  falls in the bins above (~1 bf16 ulp on those rows' outputs); behind this option only.
- "xla": the served jnp ops traced in the kernel. Mosaic's exp2 is exact on TPU, so on TPU this equals "pow2"
  (not bitwise); on the CPU interpreter it runs XLA:CPU's ops and is bitwise there (interpret tests).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mkb import stage

F32, BF16, E4M3 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
_E4M3_MAX = 448.0  # fp8_split._E4M3_MAX
_SPLIT_LO = 16.0  # fp8_split._SPLIT_LO
SCALES = ("table", "pow2", "xla")
TABLE_LEN = 768  # 256 f32 exponents x 3 mantissa regions


@dataclasses.dataclass(frozen=True)
class OprojParts:
    """oproj_parts(...): kern(x_ref, w_ref, ws_ref, [tbl_ref,] o_ref) (no scratch / semaphores / collectives).
    Operands: x bf16 [T, K], w e4m3 [K, N], ws f32 [1, N], tbl f32 [1, 768] (scale="table"); output bf16 [T, N]; all VMEM (the parent passes VMEM refs or
    stage.ToVmem(hbm), e.g. the per-layer o_proj weight)."""
    kern: object
    in_specs: tuple
    out_spec: object
    out_shape: object
    scratch: tuple
    vmem: int
    collective_id: object = None


def row_scale_xla(amax):
    """fp8_split._row_scale on the row abs-max (f32 [R, 1]), the same jnp ops."""
    amax = jnp.where(amax > 0, amax, 1.0)
    return jnp.exp2(jnp.ceil(jnp.log2(amax / _E4M3_MAX)))


def row_scale_pow2(amax):
    """The exact smallest power of two >= amax / 448 (amax f32 >= 0; 0 -> 1 as _row_scale). With amax = m 2^E,
    m in [1, 2): amax / 448 = (m / 1.75) 2^(E-8), so s = 2^(E-8) if m <= 1.75 else 2^(E-7). Normal results only
    (amax >= 2^-117; activations never come close)."""
    amax = jnp.where(amax > 0, amax, 1.0)
    bits = lax.bitcast_convert_type(amax, jnp.int32)
    expo = lax.shift_right_logical(bits, 23) & 0xFF
    frac = bits & 0x7FFFFF
    e = expo - 8 + (frac > 0x600000).astype(jnp.int32)
    return lax.bitcast_convert_type(lax.shift_left(e, 23), F32)


def scale_table():
    """The served XLA row scale per (amax exponent E, mantissa region r): f32 [1, 768], entry 3 E + r. Call once
    outside any jit (load time / step-invariant constant), on the serving device, so that XLA:TPU computes it from a
    runtime operand exactly as fp8_split._row_scale does at serve time."""
    import numpy as np
    from vllm_torchtpu.models.minimax_m3 import fp8_split
    e = np.arange(256, dtype=np.int64)
    mant = np.array([1.0, 1.75, 1.75 + 2.0 ** -7])  # r = 0 (m < 1.75: m = 1 represents it), 1 (m == 1.75), 2 (m > 1.75)
    bits = (e[:, None] << 23) | np.round((mant[None, :] - 1.0) * 2 ** 23).astype(np.int64)
    bits = np.where(e[:, None] == 0, 0, bits)  # E = 0 (zero / subnormal): amax 0 -> s(1) like _row_scale
    bits = np.where(e[:, None] == 255, 0x7F7F0000, bits)  # inf / nan rows: unused
    reps = np.asarray(bits.astype(np.uint32).view(np.float32)).reshape(-1, 1)
    return jax.jit(fp8_split._row_scale)(jax.device_put(reps)).reshape(1, TABLE_LEN)


def row_scale_table(amax, tbl):
    """tbl[3 E + r] for the row abs-max (f32 [R, 1]); tbl f32 [1, 768] from scale_table()."""
    bits = lax.bitcast_convert_type(amax, jnp.int32)
    expo = lax.shift_right_logical(bits, 23) & 0xFF
    frac = bits & 0x7FFFFF
    r = jnp.where(frac < 0x600000, 0, jnp.where(frac == 0x600000, 1, 2))
    idx = jnp.where(amax > 0, expo * 3 + r, 0)  # amax 0 -> entry 0 (= s(1))
    hit = lax.broadcasted_iota(jnp.int32, (amax.shape[0], TABLE_LEN), 1) == idx
    return jnp.sum(jnp.where(hit, tbl, 0.0), axis=1, keepdims=True)


def oproj_split(x, w, w_scale, s_table=None, *, scale=None, ntile=1):
    """Value-level drop-in for layer.oproj_split: fp8_split.split_e4m3_matmul of bf16 x [T, K], e4m3 w [K, N],
    power-of-two w_scale f32 [1, N] -> bf16 [T, N]. s_table: scale_table() (needed by the default, bitwise,
    scale="table"); scale="pow2" / "xla" without it (not bitwise on TPU, see module doc). ntile: the dot as that many
    N column tiles (same K contraction per output; TPU-bitwise, j-b89e8610: ntile 2 0.52 us vs 1.03 us VMEM-resident
    at T16). w may be a VMEM ref (sliced per tile) or a value."""
    scale = scale or "table"
    rows = x.shape[0]
    x2 = x.astype(F32)
    amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True)
    if scale == "table":
        s = row_scale_table(amax, s_table)
    else:
        s = (row_scale_xla if scale == "xla" else row_scale_pow2)(amax)
    xs = x2 / s
    # As e4m3_dot._kernel: stack [xs; xs], take lo on the second half, cast once (an fp8 row concat of T=8 rows
    # does not tile); elementwise the same terms as fp8_split.split_e4m3_terms.
    xs = jnp.concatenate([xs, xs], axis=0)
    lo = (xs - xs.astype(E4M3).astype(F32)) * _SPLIT_LO
    is_hi = lax.broadcasted_iota(jnp.int32, xs.shape, 0) < rows
    terms = jnp.where(is_hi, xs, lo).astype(E4M3)
    if ntile == 1:
        y = jnp.dot(terms, w[...], preferred_element_type=F32)
    else:
        n = w.shape[1]
        assert n % (128 * ntile) == 0, (n, ntile)
        cw = n // ntile
        y = jnp.concatenate([jnp.dot(terms, w[:, j * cw:(j + 1) * cw], preferred_element_type=F32)
                             for j in range(ntile)], axis=1)
    out = (y[:rows] + y[rows:] * (1.0 / _SPLIT_LO)) * s
    return out.astype(BF16) * w_scale.astype(BF16)


def oproj_split_cols(x, w_ref, ws_ref, s_table, o_ref, *, scale=None, chunks=1):
    """`oproj_split` of x [T, K] into o_ref [T, N] with the dot over `chunks` column chunks of the VMEM weight
    ref in a loop: the row scales and split terms once, then each chunk's dot (the same K contraction per output
    column as `ntile`, so the same bits) and epilogue. The code holds one chunk's dot instead of all N columns."""
    scale = scale or "table"
    rows = x.shape[0]
    x2 = x.astype(F32)
    amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True)
    if scale == "table":
        s = row_scale_table(amax, s_table)
    else:
        s = (row_scale_xla if scale == "xla" else row_scale_pow2)(amax)
    xs = x2 / s
    xs = jnp.concatenate([xs, xs], axis=0)
    lo = (xs - xs.astype(E4M3).astype(F32)) * _SPLIT_LO
    is_hi = lax.broadcasted_iota(jnp.int32, xs.shape, 0) < rows
    terms = jnp.where(is_hi, xs, lo).astype(E4M3)
    n = w_ref.shape[1]
    assert n % (128 * chunks) == 0, (n, chunks)
    cw = n // chunks

    def chunk(j, carry):
        cols = pl.ds(pl.multiple_of(j * cw, cw), cw)
        y = jnp.dot(terms, w_ref[:, cols], preferred_element_type=F32)
        out = (y[:rows] + y[rows:] * (1.0 / _SPLIT_LO)) * s
        o_ref[:, cols] = out.astype(BF16) * ws_ref[:, cols].astype(BF16)
        return carry
    lax.fori_loop(0, chunks, chunk, 0)


def oproj_body(x_ref, w_ref, ws_ref, *refs, scale="table", ntile=1):
    """Stage body on VMEM refs: (x, w, ws, tbl, o) for scale="table", else (x, w, ws, o)."""
    if scale == "table":
        tbl_ref, o_ref = refs
        o_ref[...] = oproj_split(x_ref[...], w_ref, ws_ref[...], tbl_ref[...], scale=scale, ntile=ntile)
    else:
        (o_ref,) = refs
        o_ref[...] = oproj_split(x_ref[...], w_ref, ws_ref[...], scale=scale, ntile=ntile)


def oproj_parts(t, k, n, *, scale="table", ntile=1):
    """Stage declaration for x bf16 [t, k] @ w e4m3 [k, n] (served c16: k 1024, n 6144). Operands x, w, ws f32
    [1, n] (+ tbl f32 [1, 768] for scale="table"); output bf16 [t, n]."""
    assert scale in SCALES, scale
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    nin = 4 if scale == "table" else 3
    # x, w, ws, (tbl + one-hot), out + the in-kernel f32 [2t, k] terms / xs and the f32 [2t, n] dot result.
    nbytes = (t * k * 2 + k * n + n * 4 + t * n * 2 + 2 * t * k * (4 + 4 + 1) + 2 * t * n * 4
              + (TABLE_LEN * 4 + t * TABLE_LEN * 4 if nin == 4 else 0))
    return OprojParts(kern=functools.partial(oproj_body, scale=scale, ntile=ntile), in_specs=(vmem,) * nin,
                      out_spec=vmem, out_shape=jax.ShapeDtypeStruct((t, n), BF16), scratch=(), vmem=nbytes)


def run_parts(parts, operands, o):
    """In a parent kernel: operands = (x, w, ws[, tbl]) and o, each a ref the body uses as is (parent VMEM) or
    stage.ToVmem(hbm_ref) (e.g. the layer's o_proj weight in HBM)."""
    stage.run(parts.kern, list(operands), [o], parts.scratch)


def _parent(*refs, parts):
    *ins, o = refs
    stage.run(parts.kern, [stage.ToVmem(r) for r in ins], [stage.ToVmem(o)], parts.scratch)


def oproj_standalone(parts, x, w, w_scale, s_table=None, *, interpret=False):
    """The stage as one gridless parent call (HBM in / out, staged through stage.run): test / AOT harness."""
    ops = [x, w, w_scale.reshape(1, -1).astype(F32)] + ([s_table] if len(parts.in_specs) == 4 else [])
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        functools.partial(_parent, parts=parts), **extra,
        in_specs=[anyspec] * len(ops), out_specs=anyspec, out_shape=parts.out_shape,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=parts.vmem + (8 << 20)),
        name="mkb_oproj_stage",
    )(*ops)


def served_oproj(x, w, w_scale):
    """The served decode op (quant.py:431 -> fp8_split.split_e4m3_matmul), for tests."""
    from vllm_torchtpu.models.minimax_m3 import fp8_split
    return fp8_split.split_e4m3_matmul(x, w, w_scale)


# ---- the served o_proj per token bucket (models/minimax_m3/quant.py MiniMaxM3Mxfp8LinearMethod.apply) -------------
# apply() picks one path per bucket from the env (rows are static at trace time), for an e4m3 [K, N] weight (the
# SP_A2A_OPROJ=gather / off o_proj: 2-D, sp_o_proj.local_weight is the weight itself) and bf16 rows:
#   W8A8 window                -> quantized_matmul                       (not mirrored: refused)
#   FP8_SPLIT MIN..MAX window  -> the VMEM_LINEARS plan's bucket (and the call fits e4m3_dot.MAX_VMEM_LIMIT):
#                                 fp8_split.split_e4m3_dot_matmul(e4m3_dot.split_dot)            "split_vmem"
#                                 (QKV_VMEM: qkv_proj only, not o_proj)
#                                 else FP8_SPLIT_BF16 ? split_e4m3_matmul(bf16=True)              "split_bf16"
#                                                     : split_e4m3_matmul                         "split"
#   FP8_CAST_MIN_ROWS (o_proj not skipped)  -> e4m3 cast linear           (not mirrored: refused)
#   FP8_WIDEN_LINEARS plan's bucket         -> e4m3_dot.widen_matmul       (not mirrored: refused)
#   else                       -> torch.matmul(x, bf16(w)) * w_scale (the e4m3 -> bf16 convert in the dot fusion;
#                                 >= 4096 rows on a materialized bf16 copy, same values)          "widen"
# Bits: "split_bf16" has the exact power-of-two row scale (fp8_split._pow2_scale), i.e. oproj_split(scale="pow2")
# for bf16 rows; "split" and "split_vmem" the XLA _row_scale (exp2, inexact on TPU for some exponents: scale="table");
# "split_vmem" forms the same e4m3 terms in its kernel (e4m3_dot._kernel, the body oproj_split follows) and
# contracts them with one fp8 Mosaic dot, the combine in XLA.
OPROJ_PREFIX = "model.layers.0.self_attn.o_proj"  # what quant._kernel_plan matches the env's suffixes against
_UPCAST_MIN_ROWS = 4096  # quant._UPCAST_MIN_ROWS


def _linear_ranges(spec):
    """quant._linear_ranges (kept JAX-only here): (suffix, lo, hi) per ``name[@lo-hi]`` entry."""
    out = []
    for entry in spec.replace(";", ",").split(","):
        name, _, rows = entry.strip().partition("@")
        if not name:
            continue
        lo, _, hi = rows.partition("-")
        out.append((name, int(lo) if lo else 0, int(hi) if hi else 1 << 30))
    return out


def _listed(spec, rows, prefix):
    return any(prefix.endswith(nm) and lo <= rows <= hi for nm, lo, hi in _linear_ranges(spec))


def served_oproj_form(rows, k, n, prefix=OPROJ_PREFIX):
    """The served o_proj path at a bucket of `rows` bf16 rows, x [rows, k] @ e4m3 w [k, n], under the current env
    (read at call / trace time, as quant.apply): "split" | "split_bf16" | "split_vmem" | "widen". Raises
    NotImplementedError for the paths not mirrored here (W8A8, FP8 cast, the widening kernel)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot
    if max(1, envs.TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS) <= rows <= envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS:
        raise NotImplementedError(f"served o_proj at {rows} rows is W8A8 (TPU_MINIMAX_M3_FP8_W8A8_*)")
    if max(1, envs.TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS) <= rows <= envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS:
        if (_listed(envs.TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS, rows, prefix)
                and e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT):
            return "split_vmem"
        return "split_bf16" if envs.TPU_MINIMAX_M3_FP8_SPLIT_BF16 else "split"
    cast_min = envs.TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS
    if cast_min and rows >= cast_min and not any(
            prefix.endswith(s) for s in envs.TPU_MINIMAX_M3_FP8_CAST_SKIP.split(",") if s):
        raise NotImplementedError(f"served o_proj at {rows} rows is the e4m3 cast linear (FP8_CAST_MIN_ROWS)")
    if (rows < _UPCAST_MIN_ROWS and _listed(envs.TPU_MINIMAX_M3_FP8_WIDEN_LINEARS, rows, prefix)
            and e4m3_dot.widen_matmul_applies(rows, k, n)):
        raise NotImplementedError(f"served o_proj at {rows} rows is e4m3_dot.widen_matmul (FP8_WIDEN_LINEARS)")
    return "widen"


def _split_dot_interpret(x, s, w):
    """e4m3_dot.split_dot in the CPU interpreter (the same kernel body)."""
    from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot
    rows = x.shape[0]
    return pl.pallas_call(e4m3_dot._kernel, out_shape=jax.ShapeDtypeStruct((2 * rows, w.shape[1]), F32),
                          interpret=True, name="minimax_m3_split_e4m3_dot")(x, s.reshape(rows), w)


def served_oproj_at(x, w, w_scale, *, form=None, interpret=False):
    """The served o_proj of bf16 x [T, K] (e4m3 w [K, N], power-of-two w_scale [N] / [1, N], any float dtype)
    as XLA ops (+ split_dot for "split_vmem"): `form` default served_oproj_form(T, K, N) under the current env."""
    from vllm_torchtpu.models.minimax_m3 import fp8_split
    from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot
    rows, k = x.shape
    form = form or served_oproj_form(rows, k, w.shape[1])
    ws = w_scale.reshape(-1)
    if form == "split":
        return fp8_split.split_e4m3_matmul(x, w, ws)
    if form == "split_bf16":
        return fp8_split.split_e4m3_matmul(x, w, ws, bf16=True)
    if form == "split_vmem":
        return fp8_split.split_e4m3_dot_matmul(x, w, ws, _split_dot_interpret if interpret else e4m3_dot.split_dot)
    assert form == "widen", form
    # quant.apply's bf16 path (as quant._widen_planned_matmul's XLA form): the scale rounds nothing (power of two).
    return jnp.dot(x, w.astype(x.dtype)) * ws.astype(x.dtype)


def kernel_scale(form):
    """oproj_split's `scale` mode giving the served row scale of an in-kernel split `form` (None: "widen", not
    in-kernel)."""
    return {"split": "table", "split_vmem": "table", "split_bf16": "pow2"}.get(form)
