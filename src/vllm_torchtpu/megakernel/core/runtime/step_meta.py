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
"""Framework-free step metadata packing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp

from ..errors import MegakernelConfigError


@dataclass(frozen=True)
class StepMeta:
    """Packed step metadata arrays/tensors `(ids_b, pos_b, pt_b, ckpt_b, roff_b)`."""

    ids_b: Any
    pos_b: Any
    pt_b: Any
    ckpt_b: Any
    roff_b: Any

    def as_tuple(self) -> tuple[Any, Any, Any, Any, Any]:
        """Return `(ids_b, pos_b, pt_b, ckpt_b, roff_b)`."""
        return (self.ids_b, self.pos_b, self.pt_b, self.ckpt_b, self.roff_b)


@runtime_checkable
class StepMetaOps(Protocol):
    """Minimal array/tensor primitive surface for `pack_step_meta`."""

    def shape(self, x: Any) -> tuple[int, ...]: ...
    def ndim(self, x: Any) -> int: ...
    def numel(self, x: Any) -> int: ...
    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any: ...
    def slice_or_pad_1d(self, x: Any, target_len: int) -> Any: ...
    def slice_or_pad_2d(self, x: Any, target_rows: int, target_cols: int) -> Any: ...
    def zeros_i32(self, shape: tuple[int, ...], *, like: Any) -> Any: ...
    def zeros_like_i32(self, x: Any) -> Any: ...
    def clip(self, x: Any, lo: int, hi: int) -> Any: ...
    def take_1d(self, table_1d: Any, idx_1d: Any) -> Any: ...
    def take_col_2d(self, table_2d: Any, col_idx_1d: Any) -> Any: ...
    def expand_1d_to_2d(self, x_1d: Any, cols: int) -> Any: ...
    def concat_cols(self, col0: Any, col1: Any) -> Any: ...
    def stack_dim0(self, xs: Sequence[Any]) -> Any: ...
    def where(self, cond: Any, x: Any, y: Any) -> Any: ...
    def gt_zero(self, x: Any) -> Any: ...
    def lt_zero(self, x: Any) -> Any: ...
    def logical_and(self, a: Any, b: Any) -> Any: ...


class JaxStepMetaOps:
    """`StepMetaOps` implementation over JAX / NumPy arrays."""

    def shape(self, x: Any) -> tuple[int, ...]:
        return tuple(int(d) for d in x.shape)

    def ndim(self, x: Any) -> int:
        return int(x.ndim)

    def numel(self, x: Any) -> int:
        return int(x.size)

    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any:
        return jnp.asarray(x).reshape(shape)

    def slice_or_pad_1d(self, x: Any, target_len: int) -> Any:
        x1 = jnp.asarray(x, dtype=jnp.int32).reshape(-1)
        n = int(x1.shape[0])
        if n >= target_len:
            return x1[:target_len]
        return jnp.pad(x1, (0, target_len - n), constant_values=0)

    def slice_or_pad_2d(self, x: Any, target_rows: int, target_cols: int) -> Any:
        arr = jnp.asarray(x, dtype=jnp.int32)
        r, c = int(arr.shape[0]), int(arr.shape[1])
        out = arr[: min(r, target_rows), : min(c, target_cols)]
        pad_r, pad_c = max(0, target_rows - r), max(0, target_cols - c)
        if pad_r > 0 or pad_c > 0:
            out = jnp.pad(out, ((0, pad_r), (0, pad_c)), constant_values=0)
        return out

    def zeros_i32(self, shape: tuple[int, ...], *, like: Any) -> Any:
        del like
        return jnp.zeros(shape, dtype=jnp.int32)

    def zeros_like_i32(self, x: Any) -> Any:
        return jnp.zeros_like(jnp.asarray(x, dtype=jnp.int32))

    def clip(self, x: Any, lo: int, hi: int) -> Any:
        return jnp.clip(jnp.asarray(x, dtype=jnp.int32), lo, hi)

    def take_1d(self, table_1d: Any, idx_1d: Any) -> Any:
        t_arr = jnp.asarray(table_1d, dtype=jnp.int32).reshape(-1)
        return t_arr[jnp.asarray(idx_1d, dtype=jnp.int32)]

    def take_col_2d(self, table_2d: Any, col_idx_1d: Any) -> Any:
        t_arr = jnp.asarray(table_2d, dtype=jnp.int32)
        idx = jnp.asarray(col_idx_1d, dtype=jnp.int32)[:, None]
        return jnp.take_along_axis(t_arr, idx, axis=1)

    def expand_1d_to_2d(self, x_1d: Any, cols: int) -> Any:
        arr = jnp.asarray(x_1d).reshape(-1, 1)
        return jnp.broadcast_to(arr, (arr.shape[0], cols))

    def concat_cols(self, col0: Any, col1: Any) -> Any:
        return jnp.concatenate(
            [jnp.asarray(col0, dtype=jnp.int32), jnp.asarray(col1, dtype=jnp.int32)],
            axis=1,
        )

    def stack_dim0(self, xs: Sequence[Any]) -> Any:
        return jnp.stack([jnp.asarray(x, dtype=jnp.int32) for x in xs], axis=0)

    def where(self, cond: Any, x: Any, y: Any) -> Any:
        return jnp.where(
            jnp.asarray(cond, dtype=jnp.bool_),
            jnp.asarray(x, dtype=jnp.int32),
            jnp.asarray(y, dtype=jnp.int32),
        )

    def gt_zero(self, x: Any) -> Any:
        return jnp.asarray(x, dtype=jnp.int32) > 0

    def lt_zero(self, x: Any) -> Any:
        return jnp.asarray(x, dtype=jnp.int32) < 0

    def logical_and(self, a: Any, b: Any) -> Any:
        return jnp.asarray(a, dtype=jnp.bool_) & jnp.asarray(b, dtype=jnp.bool_)


_JAX_STEP_META_OPS = JaxStepMetaOps()


def pack_step_meta(
    input_ids: Any,
    positions: Any,
    block_tables: Any,
    recurrent_groups: Sequence[tuple[Any, Any | None, Any | None]],
    *,
    bucket_t: int,
    tokens_per_seq: int,
    max_pages_per_seq: int,
    ops: StepMetaOps | None = None,
) -> StepMeta:
    """Pack `(ids_b, pos_b, pt_b, ckpt_b, roff_b)` for a bucket of `bucket_t` tokens."""
    eff_ops = _JAX_STEP_META_OPS if ops is None else ops
    T, B = tokens_per_seq, bucket_t
    if T <= 0:
        raise MegakernelConfigError(f"tokens_per_seq must be > 0, got {T}")
    if B <= 0:
        raise MegakernelConfigError(f"bucket_t must be > 0, got {B}")
    if B % T != 0:
        raise ValueError(f"bucket_t={B} must be divisible by tokens_per_seq={T}")
    nseq_bkt = B // T

    if eff_ops.ndim(block_tables) != 2:
        raise ValueError(
            "pack_step_meta requires 2-D block_tables (num_reqs, blocks_per_req), "
            f"got shape {eff_ops.shape(block_tables)}"
        )
    pt_b = eff_ops.slice_or_pad_2d(block_tables, nseq_bkt, max_pages_per_seq)

    ckpt_rows: list[Any] = []
    roff_rows: list[Any] = []
    for s_raw, c_raw, r_raw in recurrent_groups:
        s_src = s_raw[:, 0] if eff_ops.ndim(s_raw) == 2 else s_raw
        s_b = eff_ops.slice_or_pad_1d(s_src, nseq_bkt)
        if r_raw is not None:
            r_1d = eff_ops.reshape(r_raw, (-1,))
            s_idx = eff_ops.clip(s_b, 0, eff_ops.numel(r_1d) - 1)
            roff_g = eff_ops.take_1d(r_1d, s_idx)
        else:
            roff_g = eff_ops.zeros_i32((nseq_bkt,), like=s_b)
        if T > 1:
            if c_raw is None or eff_ops.ndim(c_raw) != 2 or eff_ops.shape(c_raw)[1] < T:
                c_sh = None if c_raw is None else eff_ops.shape(c_raw)
                raise ValueError(
                    f"pack_step_meta requires 2-D ckpt_indices with >= T={T} "
                    f"columns when tokens_per_seq={T} > 1 (got shape {c_sh})"
                )
            ckpt_g = eff_ops.slice_or_pad_2d(c_raw, nseq_bkt, T)
        else:
            if (
                r_raw is not None
                and c_raw is not None
                and eff_ops.ndim(c_raw) == 2
                and eff_ops.shape(c_raw)[1] > 1
            ):
                c_cols = eff_ops.shape(c_raw)[1]
                c_b = eff_ops.slice_or_pad_2d(c_raw, nseq_bkt, c_cols)
                r_idx = eff_ops.clip(roff_g, 0, c_cols - 1)
                read_col = eff_ops.take_col_2d(c_b, r_idx)
            else:
                read_col = eff_ops.reshape(s_b, (nseq_bkt, 1))
            write_col = eff_ops.reshape(s_b, (nseq_bkt, 1))
            ckpt_g = eff_ops.concat_cols(read_col, write_col)
            roff_g = eff_ops.where(
                eff_ops.lt_zero(roff_g), roff_g, eff_ops.zeros_like_i32(roff_g)
            )

        act_g = eff_ops.logical_and(eff_ops.gt_zero(s_b), eff_ops.gt_zero(ckpt_g[:, 0]))
        ckpt_g = eff_ops.where(
            eff_ops.reshape(act_g, (nseq_bkt, 1)),
            ckpt_g,
            eff_ops.zeros_like_i32(ckpt_g),
        )
        roff_g = eff_ops.where(act_g, roff_g, eff_ops.zeros_like_i32(roff_g))
        ckpt_rows.append(ckpt_g)
        roff_rows.append(roff_g)

    pos_1d = positions[0] if eff_ops.ndim(positions) == 2 else positions
    ids_padded = eff_ops.slice_or_pad_1d(input_ids, B)
    pos_padded = eff_ops.slice_or_pad_1d(pos_1d, B)
    if ckpt_rows:
        ckpt_b = eff_ops.stack_dim0(ckpt_rows)
        roff_b = eff_ops.stack_dim0(roff_rows)
        act_seq = eff_ops.gt_zero(ckpt_b[0, :, 0])
        act_tok = eff_ops.reshape(eff_ops.expand_1d_to_2d(act_seq, T), (B,))
        zero_b = eff_ops.zeros_i32((B,), like=ids_padded)
        ids_b = eff_ops.where(act_tok, ids_padded, zero_b)
        pos_b = eff_ops.where(act_tok, pos_padded, zero_b)
    else:
        ckpt_cols = 2 if T == 1 else T
        ckpt_b = eff_ops.zeros_i32((0, nseq_bkt, ckpt_cols), like=input_ids)
        roff_b = eff_ops.zeros_i32((0, nseq_bkt), like=input_ids)
        ids_b, pos_b = ids_padded, pos_padded
    return StepMeta(ids_b=ids_b, pos_b=pos_b, pt_b=pt_b, ckpt_b=ckpt_b, roff_b=roff_b)
