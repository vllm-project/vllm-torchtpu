"""Pallas kernels for QSA (sparse indexed attention)."""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32

_HPK = C.NQ // C.NKV  # q heads per kv head
_TOK = C.NKV * C.HD  # lanes of one token in a group row


def _attn_kernel(q_ref, k_ref, v_ref, kt_ref, vt_ref, bias_ref, tbias_ref, o_ref, *, bq: int,
                 scale: float):
    lanes = lambda o: slice(o * _TOK, (o + 1) * _TOK)
    for b in range(bq):
        q = q_ref[b]  # [NQ, NKV*HD] block-diagonal
        kt = kt_ref[b].astype(F32)  # [1, KV_ROW] open group
        vt = vt_ref[b].astype(F32)
        s = [jax.lax.dot_general(q, k_ref[b, :, lanes(o)].astype(BF16), (((1,), (1,)), ((), ())),
                                 preferred_element_type=F32) * scale + bias_ref[b]
             for o in range(C.COMPRESS)]  # 4 x [NQ, 512]
        st = [jnp.sum(q.astype(F32) * kt[:, lanes(o)], -1, keepdims=True) * scale
              + tbias_ref[b][:, o:o + 1] for o in range(C.COMPRESS)]  # 4 x [NQ, 1]
        m = functools.reduce(jnp.maximum, [jnp.max(x, -1, keepdims=True) for x in s] + st)
        e = [jnp.exp(x - m) for x in s]
        et = [jnp.exp(x - m) for x in st]
        inv = 1.0 / (sum(jnp.sum(x, -1, keepdims=True) for x in e) + sum(et))
        acc = sum(jnp.dot((x * inv).astype(BF16), v_ref[b, :, lanes(o)].astype(BF16),
                          preferred_element_type=F32) for o, x in enumerate(e))
        # Tail probabilities rounded to bf16 like the MXU path.
        acc += sum((x * inv).astype(BF16).astype(F32) * vt[:, lanes(o)] for o, x in enumerate(et))
        o_ref[b] = jnp.concatenate([acc[j * _HPK:(j + 1) * _HPK, j * C.HD:(j + 1) * C.HD]
                                    for j in range(C.NKV)], 0).astype(o_ref.dtype)


def sparse_attention(q: jax.Array, k: jax.Array, v: jax.Array, k_tail: jax.Array,
                     v_tail: jax.Array, ok: jax.Array, tail_ok: jax.Array, bq: int = 4) -> jax.Array:
    """Per-query attention over its selected groups plus its open-group tail.

    q [N, NQ, HD] bf16; k, v [N, G, KV_ROW] fp8 group rows; k_tail, v_tail [N, KV_ROW] fp8;
    ok [N, G] group mask; tail_ok [N, 4] token mask. Returns bf16 [N, NQ, HD].
    """
    n, g, _ = k.shape
    # Block-diagonal queries: head h only meets its kv head's lanes, so one M=24 dot covers both.
    eye = jnp.eye(C.NKV, dtype=q.dtype)
    qd = (q.reshape(n, C.NKV, _HPK, 1, C.HD) * eye[None, :, None, :, None]).reshape(n, C.NQ, _TOK)
    bias = jnp.where(ok, 0.0, -1e30).astype(F32)[:, None, :]
    tbias = jnp.where(tail_ok, 0.0, -1e30).astype(F32)[:, None, :]
    row = lambda w: pl.BlockSpec((bq, 1, w), lambda i: (i, 0, 0))
    grp = pl.BlockSpec((bq, g, C.KV_ROW), lambda i: (i, 0, 0))
    return pl.pallas_call(
        functools.partial(_attn_kernel, bq=bq, scale=C.HD ** -0.5),
        grid=(n // bq,),
        in_specs=[pl.BlockSpec((bq, C.NQ, _TOK), lambda i: (i, 0, 0)), grp, grp,
                  row(C.KV_ROW), row(C.KV_ROW), row(g), row(C.COMPRESS)],
        out_specs=pl.BlockSpec((bq, C.NQ, C.HD), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((n, C.NQ, C.HD), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        # CPU tests only; not inferred from the backend (anvil compiles on TPU-less hosts).
        interpret=os.environ.get("Q38JAX_PALLAS_INTERPRET", "0") == "1",
    )(qd, k, v, k_tail[:, None], v_tail[:, None], bias, tbias)
