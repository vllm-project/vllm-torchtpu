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
"""Opt-in fused Pallas kernel for the Ergo sublayer boundary (R-5).

``ERGO_FUSED_RESIDUAL_RMSNORM=1`` (default off) runs ``ergo_residual_norm``
(optional shared-expert RMSNorm + add, post-sublayer RMSNorm, gated FP32
residual mix and the next sublayer's input RMSNorm) as one row-tiled Pallas
kernel. Each row block is read from HBM once and both outputs are written once,
instead of the several XLA fusions that each re-stream the FP32
``[T, H]`` intermediates.

The kernel mirrors the PyTorch reference op for op in FP32, including the BF16
roundings, the left-to-right multiply order and the ``mean = sum / H``
reductions. Lane reductions and the EUP ``sqrt`` / ``rsqrt`` may round
differently from XLA's fusions, so results are FP32-close rather than
guaranteed bitwise.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs

_ROW_TILE = 32
_ROW_TILE_V2 = 16
_COL_TILE_V2 = 512
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


def fused_residual_norm_enabled() -> bool:
    """Whether ``ERGO_FUSED_RESIDUAL_RMSNORM`` is on (read at layer init)."""
    return envs.ERGO_FUSED_RESIDUAL_RMSNORM


def _kernel(*refs: Any, eps: float, has_shared: bool) -> None:
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = (
            refs
        )
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    b = b_ref[...].astype(jnp.float32)
    if has_shared:
        assert s_ref is not None and ss_ref is not None
        s = s_ref[...].astype(jnp.float32)
        s_rms = jnp.sqrt(jnp.mean(s * s, axis=-1, keepdims=True) + eps)
        s = (s / s_rms * ss_ref[...]).astype(branch_dtype).astype(jnp.float32)
        b = (b + s).astype(branch_dtype).astype(jnp.float32)
    b_rstd = jax.lax.rsqrt(jnp.mean(b * b, axis=-1, keepdims=True) + eps)
    b = b * b_rstd * pw_ref[...]
    residual_out = bc_ref[...] * b + rc_ref[...] * r_ref[...].astype(jnp.float32)
    next_rstd = jax.lax.rsqrt(
        jnp.mean(residual_out * residual_out, axis=-1, keepdims=True) + eps
    )
    ro_ref[...] = residual_out
    n_ref[...] = (residual_out * next_rstd * nw_ref[...]).astype(n_ref.dtype)


def _kernel_v2(
    *refs: Any, eps: float, has_shared: bool, hidden: int, col_tile: int
) -> None:
    """Column-tiled zero-spill variant (<= 26 live VREGs, rsqrt on shared).

    Stock ``_kernel`` materializes full ``(32, 8192)`` FP32 arrays (~256 VREGs
    each, ~1024 VREGs live -> heavy VREG-to-VMEM spills) and computes
    elementwise FP32 division ``s / sqrt(...)`` on the shared branch. Tiling
    across ``col_tile=512`` with ``tm=16`` keeps peak live VREGs <= 26, uses
    ``rsqrt`` on all 3 RMSNorms, halves double-buffered VMEM, and halves the
    DMA pipeline bubble at ``T=144..384``.
    """
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = (
            refs
        )
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    inv_h = jnp.float32(1.0 / hidden)

    if has_shared:
        assert s_ref is not None and ss_ref is not None
        s_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = s_ref[:, sc].astype(jnp.float32)
            part = jnp.sum(s_c * s_c, axis=-1, keepdims=True)
            s_ss = part if s_ss is None else (s_ss + part)
        s_rstd = jax.lax.rsqrt(s_ss * inv_h + eps)

        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                (s_ref[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc])
                .astype(branch_dtype)
                .astype(jnp.float32)
            )
            b_c = (b_ref[:, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            # Reuse output VMEM buffer n_ref as scratch for the summed branch
            # (overwritten with next_input in pass 4 before DMA store).
            n_ref[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)
    else:
        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = b_ref[:, sc].astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)

    b_rstd = jax.lax.rsqrt(b_ss * inv_h + eps)
    b_src = n_ref if has_shared else b_ref

    res_ss = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        b_n = b_src[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * r_ref[:, sc].astype(jnp.float32)
        ro_ref[:, sc] = res_c
        part = jnp.sum(res_c * res_c, axis=-1, keepdims=True)
        res_ss = part if res_ss is None else (res_ss + part)

    next_rstd = jax.lax.rsqrt(res_ss * inv_h + eps)
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        n_ref[:, sc] = (ro_ref[:, sc] * next_rstd * nw_ref[:, sc]).astype(n_ref.dtype)


def _fold_128_sum(sq: jax.Array, acc: jax.Array | None, col_tile: int) -> jax.Array:
    """Fold ``(tm, col_tile)`` FP32 tensor into ``(tm, 128)`` via VPU adds."""
    n_blocks = col_tile // 128
    if n_blocks == 2:
        chunk = sq[:, 0:128] + sq[:, 128:256]
    elif n_blocks == 4:
        chunk = (sq[:, 0:128] + sq[:, 128:256]) + (sq[:, 256:384] + sq[:, 384:512])
    else:
        chunk = sq[:, 0:128]
        for b in range(1, n_blocks):
            chunk = chunk + sq[:, b * 128 : (b + 1) * 128]
    return chunk if acc is None else (acc + chunk)


def _kernel_v2_fast(
    *refs: Any, eps: float, has_shared: bool, hidden: int, col_tile: int
) -> None:
    """Unrolled ``_kernel_v2`` with 128-lane folded ``vred``."""
    if col_tile % 128 != 0:
        _kernel_v2(
            *refs, eps=eps, has_shared=has_shared, hidden=hidden, col_tile=col_tile
        )
        return
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = (
            refs
        )
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    inv_h = jnp.float32(1.0 / hidden)

    if has_shared:
        assert s_ref is not None and ss_ref is not None
        s_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = s_ref[:, sc].astype(jnp.float32)
            s_ss_128 = _fold_128_sum(s_c * s_c, s_ss_128, col_tile)
        s_ss = jnp.sum(s_ss_128, axis=-1, keepdims=True)
        s_rstd = jax.lax.rsqrt(s_ss * inv_h + eps)

        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                (s_ref[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc])
                .astype(branch_dtype)
                .astype(jnp.float32)
            )
            b_c = (b_ref[:, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            n_ref[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            b_ss_128 = _fold_128_sum(b_f * b_f, b_ss_128, col_tile)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)
    else:
        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = b_ref[:, sc].astype(jnp.float32)
            b_ss_128 = _fold_128_sum(b_f * b_f, b_ss_128, col_tile)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)

    b_rstd = jax.lax.rsqrt(b_ss * inv_h + eps)
    b_src = n_ref if has_shared else b_ref

    res_ss_128 = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        b_n = b_src[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * r_ref[:, sc].astype(jnp.float32)
        ro_ref[:, sc] = res_c
        res_ss_128 = _fold_128_sum(res_c * res_c, res_ss_128, col_tile)
    res_ss = jnp.sum(res_ss_128, axis=-1, keepdims=True)

    next_rstd = jax.lax.rsqrt(res_ss * inv_h + eps)
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        n_ref[:, sc] = (ro_ref[:, sc] * next_rstd * nw_ref[:, sc]).astype(n_ref.dtype)


def fused_residual_norm_jax(
    branch: jax.Array,
    residual: jax.Array,
    post_weight: jax.Array,
    branch_coef: jax.Array,
    residual_coef: jax.Array,
    next_weight: jax.Array,
    shared: jax.Array | None = None,
    shared_scale: jax.Array | None = None,
    *,
    eps: float,
    interpret: bool = False,
    v2: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``[T, H]`` branch / residual -> (``residual_out`` f32, ``next_input``).

    ``next_input`` is in the branch dtype.
    """
    rows, hidden = int(branch.shape[0]), int(branch.shape[1])
    has_shared = shared is not None
    use_v2 = envs.ERGO_FUSED_RESIDUAL_RMSNORM_V2 if v2 is None else bool(v2)
    row_tile = _ROW_TILE_V2 if use_v2 else _ROW_TILE
    tm = rows if rows <= row_tile else row_tile
    pad_rows = (tm - (rows % tm)) % tm
    if pad_rows:
        branch = jnp.pad(branch, ((0, pad_rows), (0, 0)))
        residual = jnp.pad(residual, ((0, pad_rows), (0, 0)))
        if has_shared:
            assert shared is not None
            shared = jnp.pad(shared, ((0, pad_rows), (0, 0)))
    padded_rows = rows + pad_rows
    row_spec = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    vec_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))

    def vec(v: jax.Array) -> jax.Array:
        return v.astype(jnp.float32).reshape(1, hidden)

    inputs = [branch, residual]
    in_specs = [row_spec, row_spec]
    if has_shared:
        assert shared_scale is not None
        inputs += [shared, vec(shared_scale)]
        in_specs += [row_spec, vec_spec]
    inputs += [vec(post_weight), vec(branch_coef), vec(residual_coef), vec(next_weight)]
    in_specs += [vec_spec] * 4
    if use_v2:
        col_tile = _COL_TILE_V2 if (hidden % _COL_TILE_V2 == 0) else hidden
        use_fast = envs.ERGO_FRN_V2_FAST
        kernel_fn = functools.partial(
            _kernel_v2_fast if use_fast else _kernel_v2,
            eps=float(eps),
            has_shared=has_shared,
            hidden=int(hidden),
            col_tile=int(col_tile),
        )
        fast_tag = "_fast" if use_fast else ""
        name = f"ergo_fused_residual_norm_v2{fast_tag}" + (
            "_shared" if has_shared else ""
        )
    else:
        kernel_fn = functools.partial(_kernel, eps=float(eps), has_shared=has_shared)
        name = "ergo_fused_residual_norm" + ("_shared" if has_shared else "")
    res_out, next_out = pl.pallas_call(
        kernel_fn,
        grid=(padded_rows // tm,),
        in_specs=in_specs,
        out_specs=[row_spec, row_spec],
        out_shape=[
            jax.ShapeDtypeStruct((padded_rows, hidden), jnp.float32),
            jax.ShapeDtypeStruct((padded_rows, hidden), branch.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name=name,
    )(*inputs)
    if pad_rows:
        res_out = res_out[:rows]
        next_out = next_out[:rows]
    return res_out, next_out


# Ops built once by ``register_fused_residual_norm_ops`` outside torch.compile.
_ops: dict[str, Any] = {}


def register_fused_residual_norm_ops(eps: float) -> bool:
    """Builds the torch custom ops for ``eps``; returns whether they are usable.

    Call at layer init. A model uses one RMSNorm eps; a second, different eps
    keeps using the PyTorch path (returns False).
    """
    if _ops:
        return _ops["eps"] == float(eps)
    import torch
    from torch_tpu._internal import pallas

    eps_f = float(eps)

    def _plain(
        branch: jax.Array,
        residual: jax.Array,
        post_weight: jax.Array,
        branch_coef: jax.Array,
        residual_coef: jax.Array,
        next_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return fused_residual_norm_jax(
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            eps=eps_f,
        )

    def _with_shared(
        branch: jax.Array,
        residual: jax.Array,
        shared: jax.Array,
        shared_scale: jax.Array,
        post_weight: jax.Array,
        branch_coef: jax.Array,
        residual_coef: jax.Array,
        next_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return fused_residual_norm_jax(
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            shared=shared,
            shared_scale=shared_scale,
            eps=eps_f,
        )

    def _fake(
        branch: torch.Tensor, *rest: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rest
        return (
            branch.new_empty(branch.shape, dtype=torch.float32),
            branch.new_empty(branch.shape, dtype=branch.dtype),
        )

    plain_op = pallas.jax_op("pallas::ergo_fused_residual_norm", _plain)
    plain_op.register_fake(_fake)
    shared_op = pallas.jax_op("pallas::ergo_fused_residual_norm_shared", _with_shared)
    shared_op.register_fake(_fake)
    _ops.update(eps=eps_f, bf16=torch.bfloat16, plain=plain_op, shared=shared_op)
    return True


def can_use_fused_residual_norm(branch: Any, eps: float) -> bool:
    """Runtime gate for ``ergo_residual_norm``'s fused path.

    Traced inside the compiled forward, so it reads no environment and imports
    nothing: the ops exist only if the flag was on at layer init, and the
    default (flag off) returns at the first check.
    """
    return (
        bool(_ops)
        and _ops["eps"] == float(eps)
        and branch.device.type == "tpu"
        and branch.ndim == 2
        and branch.dtype == _ops["bf16"]
        and branch.shape[-1] % 128 == 0
    )


def fused_residual_norm(
    branch: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
    shared: Any = None,
    shared_scale: Any = None,
) -> tuple[Any, Any]:
    """Torch entry point; requires ``can_use_fused_residual_norm`` to be True."""
    if shared is not None:
        return _ops["shared"](
            branch.contiguous(),
            residual.contiguous(),
            shared.contiguous(),
            shared_scale,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
        )
    return _ops["plain"](
        branch.contiguous(),
        residual.contiguous(),
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
    )
