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
"""Jaxpr-to-Z3 symbolic executor for verifying megakernel-to-reference equivalence.

What this library enables proving:
  Given two JAX/Pallas functions (typically a production megakernel helper and
  its mathematical specification or reference implementation), tracing both via
  `jax.make_jaxpr` (with `JaxRef` standing in for Pallas `Ref` buffers) and
  evaluating them on fresh Z3 symbolic tensors proves:
      forall inputs (satisfying optional assumptions): kernel(inputs) == ref(inputs)
  at every output element, rather than sampling concrete random inputs.

Semantics & Trusted Computing Base (TCB):
  - Arithmetic (`+`, `-`, `*`, `/`, `dot_general`, `reduce_sum`) is modeled
    symbolically over exact Z3 Reals / Ints, so equivalence is proved up to
    real-valued algebra (associativity/commutativity of additions and matmuls).
  - Indexing & layout primitives (`slice`, `reshape`, `transpose`, `broadcast`,
    `concatenate`, `select_n`, `dynamic_slice`, `dynamic_update_slice`,
    `gather`, `scatter`) are modeled bit-for-bit over symbolic arrays.
  - Transcendentals (`exp`, `rsqrt`, `logistic`, `log1p`, `cos`, `sin`, etc.)
    and narrowing precision casts (`BF16`, `FP8`) are modeled as uninterpreted
    functions (`Z3UFs`). Equivalence therefore proves that both sides invoke
    the same nonlinearities and rounding boundaries on identical arguments in
    identical order (bit-exact when both lower to the same ops).
  - JAX tracing, Pallas/Mosaic lowering, XLA, and TPU hardware are trusted as
    the TCB; bit-level IEEE-754 properties (NaN-freedom, tie-breaking, bit
    packing) are proved directly in Z3 `QF_FP` / `QF_BV` in the test suites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
import z3


class JaxRef:
    """Pure-JAX mutable buffer proxy mimicking a Pallas `Ref` for tracing."""

    def __init__(self, arr: jax.Array) -> None:
        self.val = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return self.val.shape

    @property
    def dtype(self) -> Any:
        return self.val.dtype

    @property
    def ndim(self) -> int:
        return self.val.ndim

    @property
    def at(self) -> _JaxRefAt:
        return _JaxRefAt(self)

    def _norm_idx(self, idx: Any) -> tuple[Any, ...]:
        if not isinstance(idx, tuple):
            idx = (idx,)
        out: list[Any] = []
        for x in idx:
            if hasattr(x, "start") and hasattr(x, "size") and not isinstance(x, slice):
                stride = getattr(x, "stride", None)
                start = int(x.start)
                size = int(x.size)
                if stride is None or int(stride) == 1:
                    out.append(slice(start, start + size))
                else:
                    st = int(stride)
                    out.append(slice(start, start + size * st, st))
            else:
                out.append(x)
        return tuple(out)

    def __getitem__(self, idx: Any) -> jax.Array:
        if idx is Ellipsis:
            return self.val
        return self.val[self._norm_idx(idx)]

    def __setitem__(self, idx: Any, value: Any) -> None:
        if idx is Ellipsis:
            self.val = jnp.asarray(value, dtype=self.val.dtype)
        else:
            nidx = self._norm_idx(idx)
            self.val = self.val.at[nidx].set(jnp.asarray(value, dtype=self.val.dtype))


class _JaxRefAt:
    def __init__(self, parent: JaxRef, prefix: tuple[Any, ...] = ()) -> None:
        self._parent = parent
        self._prefix = prefix

    def __getitem__(self, idx: Any) -> _JaxRefView:
        norm = self._parent._norm_idx(idx)
        return _JaxRefView(self._parent, self._prefix + norm)


class _JaxRefView:
    def __init__(self, parent: JaxRef, prefix: tuple[Any, ...]) -> None:
        self._parent = parent
        self._prefix = prefix

    @property
    def at(self) -> _JaxRefAt:
        return _JaxRefAt(self._parent, self._prefix)

    def __getitem__(self, idx: Any) -> jax.Array:
        if idx is Ellipsis:
            return self._parent[self._prefix]
        return self._parent[self._prefix + self._parent._norm_idx(idx)]

    def __setitem__(self, idx: Any, value: Any) -> None:
        if idx is Ellipsis:
            self._parent[self._prefix] = value
        else:
            self._parent[self._prefix + self._parent._norm_idx(idx)] = value


@dataclass
class SymTensor:
    """Concrete-shape tensor whose entries are Z3 symbolic expressions."""

    data: np.ndarray
    dtype: Any

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size


def make_sym_tensor(
    name: str, shape: tuple[int, ...], dtype: Any = jnp.float32
) -> SymTensor:
    dt = np.dtype(dtype)
    is_int = np.issubdtype(dt, np.integer)
    is_bool = dt == np.bool_
    arr = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        suffix = "_".join(map(str, idx)) if idx else "0"
        sym_name = f"{name}_{suffix}"
        if is_bool:
            arr[idx] = z3.Bool(sym_name)
        elif is_int:
            arr[idx] = z3.Int(sym_name)
        else:
            arr[idx] = z3.Real(sym_name)
    return SymTensor(arr, dt)


def _to_z3_const(val: Any, dtype: Any) -> z3.ExprRef:
    dt = np.dtype(dtype)
    if dt == np.bool_:
        return z3.BoolVal(bool(val))
    if np.issubdtype(dt, np.integer):
        return z3.IntVal(int(val))
    return z3.RealVal(repr(float(val)))


def const_sym_tensor(val: Any) -> SymTensor:
    arr = np.asarray(val)
    dt = arr.dtype
    out = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        out[idx] = _to_z3_const(arr[idx], dt)
    return SymTensor(out, dt)


@dataclass
class Z3UFs:
    """Shared uninterpreted functions across kernel and reference traces."""

    exp: Any = field(
        default_factory=lambda: z3.Function("uf_exp", z3.RealSort(), z3.RealSort())
    )
    rsqrt: Any = field(
        default_factory=lambda: z3.Function("uf_rsqrt", z3.RealSort(), z3.RealSort())
    )
    sqrt: Any = field(
        default_factory=lambda: z3.Function("uf_sqrt", z3.RealSort(), z3.RealSort())
    )
    logistic: Any = field(
        default_factory=lambda: z3.Function("uf_sigmoid", z3.RealSort(), z3.RealSort())
    )
    log1p: Any = field(
        default_factory=lambda: z3.Function("uf_log1p", z3.RealSort(), z3.RealSort())
    )
    log: Any = field(
        default_factory=lambda: z3.Function("uf_log", z3.RealSort(), z3.RealSort())
    )
    tanh: Any = field(
        default_factory=lambda: z3.Function("uf_tanh", z3.RealSort(), z3.RealSort())
    )
    cos: Any = field(
        default_factory=lambda: z3.Function("uf_cos", z3.RealSort(), z3.RealSort())
    )
    sin: Any = field(
        default_factory=lambda: z3.Function("uf_sin", z3.RealSort(), z3.RealSort())
    )
    pow_fn: Any = field(
        default_factory=lambda: z3.Function(
            "uf_pow", z3.RealSort(), z3.RealSort(), z3.RealSort()
        )
    )
    bf16_round: Any = field(
        default_factory=lambda: z3.Function("uf_bf16", z3.RealSort(), z3.RealSort())
    )
    fp8_round: Any = field(
        default_factory=lambda: z3.Function("uf_fp8", z3.RealSort(), z3.RealSort())
    )
    round_idempotent: bool = True

    def apply_bf16(self, x: z3.ExprRef) -> z3.ExprRef:
        if self.round_idempotent and z3.is_app(x) and x.decl() == self.bf16_round:
            return x
        return self.bf16_round(x)

    def apply_fp8(self, x: z3.ExprRef) -> z3.ExprRef:
        if self.round_idempotent and z3.is_app(x) and x.decl() == self.fp8_round:
            return x
        return self.fp8_round(x)


def _elemwise_unary(a: SymTensor, fn: Any, out_dtype: Any = None) -> SymTensor:
    out = np.empty(a.shape, dtype=object)
    for idx in np.ndindex(a.shape):
        out[idx] = fn(a.data[idx])
    return SymTensor(out, a.dtype if out_dtype is None else np.dtype(out_dtype))


def _elemwise_binary(
    a: SymTensor, b: SymTensor, fn: Any, out_dtype: Any = None
) -> SymTensor:
    shape = np.broadcast_shapes(a.shape, b.shape)
    da = np.broadcast_to(a.data, shape)
    db = np.broadcast_to(b.data, shape)
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        out[idx] = fn(da[idx], db[idx])
    return SymTensor(out, a.dtype if out_dtype is None else np.dtype(out_dtype))


def _z3_max(x: z3.ExprRef, y: z3.ExprRef) -> z3.ExprRef:
    return z3.If(x >= y, x, y)


def _z3_min(x: z3.ExprRef, y: z3.ExprRef) -> z3.ExprRef:
    return z3.If(x <= y, x, y)


def _as_concrete_int(e: z3.ExprRef) -> int | None:
    if z3.is_int_value(e):
        return e.as_long()
    s = z3.simplify(e)
    if z3.is_int_value(s):
        return s.as_long()
    return None


def eval_jaxpr_z3(
    closed_jaxpr: jcore.ClosedJaxpr,
    args: list[SymTensor],
    ufs: Z3UFs | None = None,
) -> list[SymTensor]:
    """Symbolically execute a `ClosedJaxpr` over `SymTensor` inputs."""
    if ufs is None:
        ufs = Z3UFs()
    jaxpr = closed_jaxpr.jaxpr
    env: dict[Any, SymTensor] = {}

    for v, c in zip(jaxpr.constvars, closed_jaxpr.consts):
        env[v] = const_sym_tensor(c)
    for v, a in zip(jaxpr.invars, args):
        assert a.shape == v.aval.shape, f"Shape mismatch: {a.shape} vs {v.aval.shape}"
        env[v] = a

    def read(atom: Any) -> SymTensor:
        if isinstance(atom, jcore.Literal):
            return const_sym_tensor(atom.val)
        return env[atom]

    for eqn in jaxpr.eqns:
        prim = eqn.primitive.name
        invals = [read(v) for v in eqn.invars]
        params = eqn.params
        out_avals = [v.aval for v in eqn.outvars]

        if prim in ("pjit", "jit", "xla_call", "custom_jvp_call"):
            sub = params.get("jaxpr") or params.get("call_jaxpr")
            if isinstance(sub, jcore.ClosedJaxpr):
                outs = eval_jaxpr_z3(sub, invals, ufs)
            else:
                outs = eval_jaxpr_z3(jcore.ClosedJaxpr(sub, ()), invals, ufs)
        elif prim == "add":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: x + y, out_avals[0].dtype
                )
            ]
        elif prim == "sub":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: x - y, out_avals[0].dtype
                )
            ]
        elif prim == "mul":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: x * y, out_avals[0].dtype
                )
            ]
        elif prim == "div":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: x / y, out_avals[0].dtype
                )
            ]
        elif prim == "rem":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: x % y, out_avals[0].dtype
                )
            ]
        elif prim == "neg":
            outs = [_elemwise_unary(invals[0], lambda x: -x)]
        elif prim == "max":
            outs = [_elemwise_binary(invals[0], invals[1], _z3_max)]
        elif prim == "min":
            outs = [_elemwise_binary(invals[0], invals[1], _z3_min)]
        elif prim == "clamp":
            lo, x, hi = invals
            outs = [
                _elemwise_binary(
                    _elemwise_binary(x, lo, _z3_max), hi, _z3_min, out_avals[0].dtype
                )
            ]
        elif prim == "abs":
            outs = [_elemwise_unary(invals[0], lambda x: z3.If(x >= 0, x, -x))]
        elif prim == "sign":

            def _z3_sign(x: z3.ExprRef) -> z3.ExprRef:
                one = z3.IntVal(1) if z3.is_int(x) else z3.RealVal(1)
                neg_one = z3.IntVal(-1) if z3.is_int(x) else z3.RealVal(-1)
                zero = z3.IntVal(0) if z3.is_int(x) else z3.RealVal(0)
                return z3.If(x > 0, one, z3.If(x < 0, neg_one, zero))

            outs = [_elemwise_unary(invals[0], _z3_sign)]
        elif prim == "eq":
            outs = [
                _elemwise_binary(invals[0], invals[1], lambda x, y: x == y, np.bool_)
            ]
        elif prim == "ne":
            outs = [
                _elemwise_binary(invals[0], invals[1], lambda x, y: x != y, np.bool_)
            ]
        elif prim == "lt":
            outs = [
                _elemwise_binary(invals[0], invals[1], lambda x, y: x < y, np.bool_)
            ]
        elif prim == "le":
            outs = [
                _elemwise_binary(invals[0], invals[1], lambda x, y: x <= y, np.bool_)
            ]
        elif prim == "gt":
            outs = [
                _elemwise_binary(invals[0], invals[1], lambda x, y: x > y, np.bool_)
            ]
        elif prim == "ge":
            outs = [
                _elemwise_binary(invals[0], invals[1], lambda x, y: x >= y, np.bool_)
            ]
        elif prim == "and":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: z3.And(x, y), np.bool_
                )
            ]
        elif prim == "or":
            outs = [
                _elemwise_binary(
                    invals[0], invals[1], lambda x, y: z3.Or(x, y), np.bool_
                )
            ]
        elif prim == "not":
            outs = [_elemwise_unary(invals[0], z3.Not, np.bool_)]
        elif prim == "exp":
            outs = [_elemwise_unary(invals[0], ufs.exp)]
        elif prim == "rsqrt":
            outs = [_elemwise_unary(invals[0], ufs.rsqrt)]
        elif prim == "sqrt":
            outs = [_elemwise_unary(invals[0], ufs.sqrt)]
        elif prim == "logistic":
            outs = [_elemwise_unary(invals[0], ufs.logistic)]
        elif prim == "log1p":
            outs = [_elemwise_unary(invals[0], ufs.log1p)]
        elif prim == "log":
            outs = [_elemwise_unary(invals[0], ufs.log)]
        elif prim == "tanh":
            outs = [_elemwise_unary(invals[0], ufs.tanh)]
        elif prim == "cos":
            outs = [_elemwise_unary(invals[0], ufs.cos)]
        elif prim == "sin":
            outs = [_elemwise_unary(invals[0], ufs.sin)]
        elif prim == "pow":
            outs = [_elemwise_binary(invals[0], invals[1], ufs.pow_fn)]
        elif prim == "integer_pow":
            y = params["y"]
            if y == 2:
                outs = [_elemwise_unary(invals[0], lambda x: x * x)]
            elif y == 1:
                outs = [invals[0]]
            elif y == 0:
                outs = [
                    const_sym_tensor(np.ones(invals[0].shape, dtype=out_avals[0].dtype))
                ]
            else:
                outs = [_elemwise_unary(invals[0], lambda x, exp=y: x**exp)]
        elif prim == "convert_element_type":
            src_dt = np.dtype(invals[0].dtype)
            dst_dt = np.dtype(params["new_dtype"])
            if dst_dt == jnp.bfloat16 and src_dt != jnp.bfloat16:
                outs = [_elemwise_unary(invals[0], ufs.apply_bf16, dst_dt)]
            elif dst_dt == jnp.float8_e4m3fn and src_dt != jnp.float8_e4m3fn:
                outs = [_elemwise_unary(invals[0], ufs.apply_fp8, dst_dt)]
            elif src_dt == jnp.bfloat16 and dst_dt == np.float32:
                outs = [SymTensor(invals[0].data.copy(), dst_dt)]
            elif np.issubdtype(src_dt, np.integer) and np.issubdtype(
                dst_dt, np.floating
            ):
                outs = [_elemwise_unary(invals[0], z3.ToReal, dst_dt)]
            elif src_dt == np.bool_ and np.issubdtype(dst_dt, np.integer):
                outs = [
                    _elemwise_unary(
                        invals[0],
                        lambda x: z3.If(x, z3.IntVal(1), z3.IntVal(0)),
                        dst_dt,
                    )
                ]
            elif src_dt == np.bool_ and np.issubdtype(dst_dt, np.floating):
                outs = [
                    _elemwise_unary(
                        invals[0],
                        lambda x: z3.If(x, z3.RealVal(1), z3.RealVal(0)),
                        dst_dt,
                    )
                ]
            else:
                outs = [SymTensor(invals[0].data.copy(), dst_dt)]
        elif prim == "select_n":
            pred, fval, tval = invals
            shape = np.broadcast_shapes(pred.shape, fval.shape, tval.shape)
            dp = np.broadcast_to(pred.data, shape)
            df = np.broadcast_to(fval.data, shape)
            dt_ = np.broadcast_to(tval.data, shape)
            out = np.empty(shape, dtype=object)
            for idx in np.ndindex(shape):
                p = dp[idx]
                if z3.is_true(p):
                    out[idx] = dt_[idx]
                elif z3.is_false(p):
                    out[idx] = df[idx]
                else:
                    out[idx] = z3.If(p, dt_[idx], df[idx])
            outs = [SymTensor(out, out_avals[0].dtype)]
        elif prim == "broadcast_in_dim":
            x = invals[0]
            shape = params["shape"]
            bdims = params["broadcast_dimensions"]
            tmp_shape = [1] * len(shape)
            for src_axis, dst_axis in enumerate(bdims):
                tmp_shape[dst_axis] = x.shape[src_axis]
            reshaped = x.data.reshape(tmp_shape)
            outs = [SymTensor(np.broadcast_to(reshaped, shape).copy(), x.dtype)]
        elif prim == "reshape":
            x = invals[0]
            dims = params.get("dimensions")
            d = np.transpose(x.data, dims) if dims is not None else x.data
            outs = [SymTensor(d.reshape(params["new_sizes"]).copy(), x.dtype)]
        elif prim == "squeeze":
            x = invals[0]
            outs = [
                SymTensor(np.squeeze(x.data, axis=params["dimensions"]).copy(), x.dtype)
            ]
        elif prim == "transpose":
            x = invals[0]
            outs = [
                SymTensor(np.transpose(x.data, params["permutation"]).copy(), x.dtype)
            ]
        elif prim == "slice":
            x = invals[0]
            starts = params["start_indices"]
            limits = params["limit_indices"]
            strides = params.get("strides") or (1,) * len(starts)
            sl = tuple(slice(s, lim, st) for s, lim, st in zip(starts, limits, strides))
            outs = [SymTensor(x.data[sl].copy(), x.dtype)]
        elif prim == "concatenate":
            axis = params["dimension"]
            outs = [
                SymTensor(
                    np.concatenate([v.data for v in invals], axis=axis),
                    out_avals[0].dtype,
                )
            ]
        elif prim == "stack":
            axis = params["axis"]
            outs = [
                SymTensor(
                    np.stack([v.data for v in invals], axis=axis), out_avals[0].dtype
                )
            ]
        elif prim == "pad":
            x, pad_val = invals[0], invals[1]
            pv = pad_val.data.item()
            cfg = params["padding_config"]
            out_shape = out_avals[0].shape
            out = np.full(out_shape, pv, dtype=object)
            for idx in np.ndindex(x.shape):
                dst = tuple(
                    lo + i * (inter + 1) for i, (lo, _hi, inter) in zip(idx, cfg)
                )
                if all(0 <= d < s for d, s in zip(dst, out_shape)):
                    out[dst] = x.data[idx]
            outs = [SymTensor(out, x.dtype)]
        elif prim == "iota":
            shape = params["shape"]
            dim = params["dimension"]
            dt = params["dtype"]
            grid = np.broadcast_to(
                np.arange(shape[dim], dtype=np.int64).reshape(
                    tuple(shape[dim] if i == dim else 1 for i in range(len(shape)))
                ),
                shape,
            )
            outs = [const_sym_tensor(grid.astype(dt))]
        elif prim == "reduce_sum":
            x = invals[0]
            axes = params["axes"]
            out_shape = out_avals[0].shape
            out = np.empty(out_shape, dtype=object)
            keep_axes = [i for i in range(x.ndim) if i not in axes]
            red_shape = tuple(x.shape[a] for a in axes)
            for out_idx in np.ndindex(out_shape):
                terms = []
                for red_idx in np.ndindex(red_shape):
                    full = [0] * x.ndim
                    for ka, v in zip(keep_axes, out_idx):
                        full[ka] = v
                    for ra, v in zip(axes, red_idx):
                        full[ra] = v
                    terms.append(x.data[tuple(full)])
                acc = terms[0]
                for t in terms[1:]:
                    acc = acc + t
                out[out_idx] = acc
            outs = [SymTensor(out, out_avals[0].dtype)]
        elif prim == "dynamic_slice":
            x = invals[0]
            slice_sizes = params["slice_sizes"]
            starts = [v.data.item() for v in invals[1:]]
            out = np.empty(slice_sizes, dtype=object)
            clamped: list[Any] = []
            for st, dim, sz in zip(starts, x.shape, slice_sizes):
                ci = _as_concrete_int(st)
                if ci is not None:
                    clamped.append(max(0, min(ci, dim - sz)))
                else:
                    clamped.append(
                        z3.If(
                            st < 0,
                            z3.IntVal(0),
                            z3.If(st > dim - sz, z3.IntVal(dim - sz), st),
                        )
                    )
            sym_dims = [d for d, c in enumerate(clamped) if not isinstance(c, int)]
            for out_idx in np.ndindex(slice_sizes):
                if not sym_dims:
                    src_idx = tuple(clamped[d] + out_idx[d] for d in range(x.ndim))
                    out[out_idx] = x.data[src_idx]
                else:
                    ranges = [x.shape[d] - slice_sizes[d] + 1 for d in sym_dims]
                    val = None
                    for cand in reversed(list(np.ndindex(*ranges))):
                        src = list(out_idx)
                        conds = []
                        for d in range(x.ndim):
                            if isinstance(clamped[d], int):
                                src[d] = clamped[d] + out_idx[d]
                        for d, cval in zip(sym_dims, cand):
                            src[d] = cval + out_idx[d]
                            conds.append(clamped[d] == z3.IntVal(cval))
                        elem = x.data[tuple(src)]
                        if val is None:
                            val = elem
                        else:
                            cond = z3.And(*conds) if len(conds) > 1 else conds[0]
                            val = z3.If(cond, elem, val)
                    out[out_idx] = val
            outs = [SymTensor(out, x.dtype)]
        elif prim == "dynamic_update_slice":
            x, upd = invals[0], invals[1]
            starts = [v.data.item() for v in invals[2:]]
            out = x.data.copy()
            clamped_i = []
            for st, dim, sz in zip(starts, x.shape, upd.shape):
                ci = _as_concrete_int(st)
                assert ci is not None, f"Symbolic dynamic_update_slice start: {st}"
                clamped_i.append(max(0, min(ci, dim - sz)))
            for u_idx in np.ndindex(upd.shape):
                dst = tuple(clamped_i[d] + u_idx[d] for d in range(x.ndim))
                out[dst] = upd.data[u_idx]
            outs = [SymTensor(out, x.dtype)]
        elif prim == "scatter":
            operand, indices, updates = invals[0], invals[1], invals[2]
            dnums = params["dimension_numbers"]
            out = operand.data.copy()
            idx_shape = (
                indices.shape[:-1]
                if (
                    dnums.inserted_window_dims
                    or len(dnums.scatter_dims_to_operand_dims) == indices.shape[-1]
                )
                else indices.shape
            )
            upd_win_shape = tuple(updates.shape[d] for d in dnums.update_window_dims)
            b_dims = [
                d for d in range(updates.ndim) if d not in dnums.update_window_dims
            ]
            win_op_dims = [
                d for d in range(operand.ndim) if d not in dnums.inserted_window_dims
            ]
            for b_idx in np.ndindex(idx_shape):
                idx_vec = indices.data[b_idx]
                if not isinstance(idx_vec, np.ndarray):
                    idx_vec = np.array([idx_vec], dtype=object)
                c_idx = [_as_concrete_int(e) for e in idx_vec.ravel()]
                assert all(c is not None for c in c_idx), f"Symbolic scatter: {idx_vec}"
                for w_idx in np.ndindex(upd_win_shape):
                    u_full = [0] * updates.ndim
                    for bd, bv in zip(b_dims, b_idx):
                        u_full[bd] = bv
                    for wd, wv in zip(dnums.update_window_dims, w_idx):
                        u_full[wd] = wv
                    o_full = [0] * operand.ndim
                    for od, wv in zip(win_op_dims, w_idx):
                        o_full[od] += wv
                    for sc_d, cv in zip(dnums.scatter_dims_to_operand_dims, c_idx):
                        assert cv is not None
                        o_full[sc_d] += cv
                    if all(
                        0 <= o_full[d] < operand.shape[d] for d in range(operand.ndim)
                    ):
                        out[tuple(o_full)] = updates.data[tuple(u_full)]
            outs = [SymTensor(out, operand.dtype)]
        elif prim == "gather":
            operand, indices = invals[0], invals[1]
            dnums = params["dimension_numbers"]
            slice_sizes = params["slice_sizes"]
            out_shape = out_avals[0].shape
            out = np.empty(out_shape, dtype=object)
            offset_dims = set(dnums.offset_dims)
            batch_dims = [d for d in range(len(out_shape)) if d not in offset_dims]
            op_batch = getattr(dnums, "operand_batching_dims", ())
            idx_batch = getattr(dnums, "start_indices_batching_dims", ())
            collapsed = set(dnums.collapsed_slice_dims) | set(op_batch)
            win_op_dims = [d for d in range(operand.ndim) if d not in collapsed]
            for o_idx in np.ndindex(out_shape):
                b_idx = tuple(o_idx[d] for d in batch_dims)
                w_idx = tuple(o_idx[d] for d in dnums.offset_dims)
                idx_vec = (
                    indices.data[b_idx]
                    if len(b_idx) < indices.ndim
                    else np.array([indices.data[b_idx]], dtype=object)
                )
                if not isinstance(idx_vec, np.ndarray):
                    idx_vec = np.array([idx_vec], dtype=object)
                c_idx = [_as_concrete_int(e) for e in idx_vec.ravel()]
                base_src = [0] * operand.ndim
                for od, wv in zip(win_op_dims, w_idx):
                    base_src[od] += wv
                for ob_d, ib_d in zip(op_batch, idx_batch):
                    base_src[ob_d] = b_idx[ib_d]
                if all(c is not None for c in c_idx):
                    src = list(base_src)
                    for sc_d, cv in zip(dnums.start_index_map, c_idx):
                        assert cv is not None
                        max_v = operand.shape[sc_d] - slice_sizes[sc_d]
                        src[sc_d] += max(0, min(cv, max_v))
                    out[o_idx] = operand.data[tuple(src)]
                else:
                    sym_pos = [k for k, c in enumerate(c_idx) if c is None]
                    doms = [
                        operand.shape[dnums.start_index_map[k]]
                        - slice_sizes[dnums.start_index_map[k]]
                        + 1
                        for k in sym_pos
                    ]
                    val = None
                    for cand in reversed(list(np.ndindex(*doms))):
                        src = list(base_src)
                        conds = []
                        for k, sc_d in enumerate(dnums.start_index_map):
                            cv = c_idx[k]
                            if cv is not None:
                                max_v = operand.shape[sc_d] - slice_sizes[sc_d]
                                src[sc_d] += max(0, min(cv, max_v))
                        for k, cval in zip(sym_pos, cand):
                            sc_d = dnums.start_index_map[k]
                            src[sc_d] += cval
                            raw_e = idx_vec.ravel()[k]
                            max_v = operand.shape[sc_d] - slice_sizes[sc_d]
                            clamped_e = z3.If(
                                raw_e < 0,
                                z3.IntVal(0),
                                z3.If(raw_e > max_v, z3.IntVal(max_v), raw_e),
                            )
                            conds.append(clamped_e == z3.IntVal(cval))
                        elem = operand.data[tuple(src)]
                        if val is None:
                            val = elem
                        else:
                            cond = z3.And(*conds) if len(conds) > 1 else conds[0]
                            val = z3.If(cond, elem, val)
                    out[o_idx] = val
            outs = [SymTensor(out, operand.dtype)]
        elif prim == "dot_general":
            lhs, rhs = invals[0], invals[1]
            (lhs_c, rhs_c), (lhs_b, rhs_b) = params["dimension_numbers"]
            out_shape = out_avals[0].shape
            out = np.empty(out_shape, dtype=object)
            lhs_free = [i for i in range(lhs.ndim) if i not in lhs_b and i not in lhs_c]
            rhs_free = [i for i in range(rhs.ndim) if i not in rhs_b and i not in rhs_c]
            nb = len(lhs_b)
            nlf = len(lhs_free)
            c_shape = tuple(lhs.shape[a] for a in lhs_c)
            for o_idx in np.ndindex(out_shape):
                b_vals = o_idx[:nb]
                lf_vals = o_idx[nb : nb + nlf]
                rf_vals = o_idx[nb + nlf :]
                terms = []
                for c_vals in np.ndindex(c_shape):
                    li = [0] * lhs.ndim
                    ri = [0] * rhs.ndim
                    for a, v in zip(lhs_b, b_vals):
                        li[a] = v
                    for a, v in zip(rhs_b, b_vals):
                        ri[a] = v
                    for a, v in zip(lhs_free, lf_vals):
                        li[a] = v
                    for a, v in zip(rhs_free, rf_vals):
                        ri[a] = v
                    for a, v in zip(lhs_c, c_vals):
                        li[a] = v
                    for a, v in zip(rhs_c, c_vals):
                        ri[a] = v
                    terms.append(lhs.data[tuple(li)] * rhs.data[tuple(ri)])
                acc = terms[0]
                for t in terms[1:]:
                    acc = acc + t
                out[o_idx] = acc
            outs = [SymTensor(out, out_avals[0].dtype)]
        elif prim in ("stop_gradient", "copy", "device_put"):
            outs = [invals[0]]
        else:
            raise NotImplementedError(
                f"Unsupported Jaxpr primitive: {prim} (params={params})"
            )

        for v, o in zip(eqn.outvars, outs):
            env[v] = o

    return [read(v) for v in jaxpr.outvars]


def assert_tensors_equivalent(
    a: SymTensor,
    b: SymTensor,
    *,
    assumptions: list[z3.ExprRef] | None = None,
    label: str = "tensor",
) -> None:
    """Prove via Z3 UNSAT that `a[idx] == b[idx]` for all indices and inputs.

    Queries Z3 for any assignment satisfying `assumptions` where at least one
    element differs (`Or_idx (a[idx] != b[idx])`). UNSAT constitutes a universal
    proof of equivalence; SAT prints a concrete counterexample.
    """
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    s = z3.Solver()
    if assumptions:
        for cond in assumptions:
            s.add(cond)
    diffs = [a.data[idx] != b.data[idx] for idx in np.ndindex(a.shape)]
    s.add(z3.Or(*diffs))
    res = s.check()
    if res == z3.unsat:
        return
    if res == z3.sat:
        m = s.model()
        for idx in np.ndindex(a.shape):
            if z3.is_true(m.evaluate(a.data[idx] != b.data[idx])):
                raise AssertionError(
                    f"Counterexample at {label}{idx}: "
                    f"lhs={m.evaluate(a.data[idx])}, rhs={m.evaluate(b.data[idx])}"
                )
        raise AssertionError(f"Counterexample found for {label}: {m}")
    raise AssertionError(f"Z3 returned {res} for {label}: {s.reason_unknown()}")
