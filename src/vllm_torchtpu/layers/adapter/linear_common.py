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
import functools
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import jax
import jax.numpy as jnp
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Some layers have their `.weight` read raw -- bypassing the linear method's
# `apply` -- by code that assumes vLLM's `[n_out, n_in]` layout. Flipping those
# to (k, n) corrupts the consumer silently, so they keep the upstream layout.
#
# The requirement belongs to the *consumer*, not to a name list here: the
# module that reads the weight raw sets this attribute on the linear layer in
# its own `__init__`. That runs during model construction, before any
# `process_weights_after_loading`, so it is set by the time the layout decision
# is made -- and it moves with the code if a layer is renamed, which a
# name-matched list would not.
KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"

# Idempotence guard, set by the linear method once it has flipped a weight.
# Not how `apply` picks its contraction -- that keys off the marker above.
#
# It has to be a stored flag rather than a property of the weight: the flip
# cannot be recovered from the shape (`o_proj` and friends are square in most
# models), and encoding it in a Parameter subclass does not survive vLLM's
# `replace_parameter`, which re-wraps by type. Meanwhile
# `process_weights_after_loading` IS re-entered by vLLM's reload paths
# (`dummy_loader`, `reload/layerwise`), where a second flip would transpose
# back and silently corrupt the values.
WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
PREQUANT_SLOT_ATTR = "_tpu_prequant_slot"


@dataclass
class PrequantSlot:
    """Single-use slot passing pre-quantized `(x_q, x_s)` into `fp8.py:apply`."""

    value: tuple[torch.Tensor, torch.Tensor] | None = None


# Shape-gated single-K fused-quant INT8 Pallas prefill on TPU v6e (Trillium).
# Only shapes measured faster than XLA W8A8 on v6e are enabled; TP=2 down_proj
# (12800, 5120) is excluded because it is slower in single-K mode.
_V6E_FUSED_PREFILL_VMEM_LIMIT = 64 * 1024 * 1024
_V6E_FUSED_PREFILL_TILES: dict[tuple[int, int], tuple[int, int]] = {
    (5120, 2560): (1024, 2560),  # TP=4 qkv_proj  (grid_n=1 W-pinned)
    (2048, 5120): (1024, 5120),  # TP=4 o_proj    (grid_n=1 W-pinned)
    (4096, 5120): (
        512,
        5120,
    ),  # TP=2 o_proj    (grid_n=1 W-pinned, bm=384 at m=5760, 46 MiB VMEM)
    (6400, 5120): (512, 5120),  # TP=4 down_proj (grid_n=1 W-pinned)
    (5120, 12800): (1024, 1280),  # TP=4 gate_up   (grid_n=10)
    (5120, 25600): (1024, 2560),  # TP=2 gate_up   (grid_n=10)
}


def _estimate_fused_prefill_vmem_bytes(bm: int, k: int, n: int, bn: int) -> int:
    grid_n = n // bn
    x_buf = 2 * bm * k * 2
    sw_buf = n * 4
    if grid_n == 1:
        return (
            x_buf
            + (k * n)
            + sw_buf
            + (2 * bm * n * 2)
            + (bm * k + bm * 4)
            + (bm * n * 4)
        )
    return (
        x_buf
        + (2 * k * bn)
        + sw_buf
        + (2 * bm * bn * 2)
        + (bm * k + bm * 4)
        + (bm * bn * 4)
    )


def _resolve_v6e_fused_prefill_tiles(m: int, k: int, n: int) -> tuple[int, int] | None:
    if m < 384 or k % 128 != 0 or n % 128 != 0:
        return None
    base = _V6E_FUSED_PREFILL_TILES.get((k, n))
    if base is None:
        return None
    base_bm, bn = base
    if n % bn != 0 or bn % 128 != 0:
        return None
    grid_n = n // bn
    min_bm = 512 if grid_n > 1 else 128
    # Prefer largest 128-aligned tile <= min(base_bm, m) that divides m cleanly
    # (includes 384/128 so the TP=2 ring M/2=5760 uses W-pinned o_proj, bm=384).
    candidates = [base_bm, 1024, 512, 384, 256, 128]
    bm = None
    for cand in candidates:
        if (
            cand <= min(base_bm, m)
            and cand >= min_bm
            and m % cand == 0
            and cand % 128 == 0
            and _estimate_fused_prefill_vmem_bytes(cand, k, n, bn)
            <= _V6E_FUSED_PREFILL_VMEM_LIMIT
        ):
            bm = cand
            break
    if bm is None:
        return None
    return bm, bn


def _fused_prefill_kernel_single_n(x_ref, w_ref, sw_ref, o_ref):
    xf = x_ref[...].astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    zero = amax == 0.0
    sx = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
    sx_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
    xq = jnp.clip(jnp.round(xf * sx_inv), -127.0, 127.0).astype(jnp.int8)
    dot_i32 = jax.lax.dot_general(
        xq, w_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    o_ref[...] = (dot_i32.astype(jnp.float32) * sx * sw_ref[...][None, :]).astype(
        o_ref.dtype
    )


def _fused_prefill_kernel_single_n_zs(half_ref, x_ref, w_ref, sw_ref, o_ref):
    """Zero-slice single-N W-pinned INT8 prefill; row block set by scalar prefetch."""
    del half_ref  # Used only by BlockSpec index lambda via scalar prefetch.
    _fused_prefill_kernel_single_n(x_ref, w_ref, sw_ref, o_ref)


def _fused_prefill_kernel_multi_n(
    x_ref, w_ref, sw_ref, o_ref, xq_cache, sx_cache, *, bn: int
):
    nind = pl.program_id(1)

    @pl.when(nind == 0)
    def _quant_x():
        xf = x_ref[...].astype(jnp.float32)
        amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
        zero = amax == 0.0
        sx = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
        sx_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
        xq = jnp.clip(jnp.round(xf * sx_inv), -127.0, 127.0).astype(jnp.int8)
        xq_cache[...] = xq
        sx_cache[...] = sx

    dot_i32 = jax.lax.dot_general(
        xq_cache[...],
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    sw_tile = sw_ref[pl.ds(nind * bn, bn)][None, :]
    o_ref[...] = (dot_i32.astype(jnp.float32) * sx_cache[...] * sw_tile).astype(
        o_ref.dtype
    )


def _fused_swiglu_down_kernel_single_n(gu_ref, w_ref, sw_ref, o_ref, *, k: int):
    """Fused SiluAndMul (vLLM bf16 rounding) + INT8 quant + W-pinned down_proj."""
    gate = gu_ref[:, :k]
    up = gu_ref[:, k:]
    act_bf16 = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
    act_f32 = act_bf16.astype(jnp.float32)
    amax = jnp.max(jnp.abs(act_f32), axis=-1, keepdims=True)
    zero = amax == 0.0
    sx = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
    sx_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
    xq = jnp.clip(jnp.round(act_f32 * sx_inv), -127.0, 127.0).astype(jnp.int8)
    dot_i32 = jax.lax.dot_general(
        xq, w_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    o_ref[...] = (dot_i32.astype(jnp.float32) * sx * sw_ref[...][None, :]).astype(
        o_ref.dtype
    )


def _fused_swiglu_down_half_kernel(gate_ref, up_ref, w_ref, sw_ref, o_ref):
    """One K-half of fused SiluAndMul + INT8 quant + W-pinned down_proj (TP=2)."""
    gate = gate_ref[...]
    up = up_ref[...]
    act_bf16 = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
    act_f32 = act_bf16.astype(jnp.float32)
    amax = jnp.max(jnp.abs(act_f32), axis=-1, keepdims=True)
    zero = amax == 0.0
    sx = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
    sx_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
    xq = jnp.clip(jnp.round(act_f32 * sx_inv), -127.0, 127.0).astype(jnp.int8)
    dot_i32 = jax.lax.dot_general(
        xq, w_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
    )
    o_ref[...] = (dot_i32.astype(jnp.float32) * sx * sw_ref[...][None, :]).astype(
        o_ref.dtype
    )


@functools.cache
def _build_v6e_fused_swiglu_down_half(
    m: int, k_half: int, n: int, bm: int, half_idx: int, out_dtype: jnp.dtype
):
    return pl.pallas_call(
        _fused_swiglu_down_half_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k_half), lambda a: (a, half_idx)),
                pl.BlockSpec((bm, k_half), lambda a: (a, half_idx + 2)),
                pl.BlockSpec((k_half, n), lambda a: (half_idx, 0)),
                pl.BlockSpec((n,), lambda a: (0,)),
            ],
            out_specs=pl.BlockSpec((bm, n), lambda a: (a, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_fused_swiglu_down_h{half_idx}_m{m}_kh{k_half}_n{n}_b{bm}",
    )


@functools.cache
def _build_v6e_fused_swiglu_down(m: int, k: int, n: int, bm: int, out_dtype: jnp.dtype):
    kern = functools.partial(_fused_swiglu_down_kernel_single_n, k=k)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, 2 * k), lambda a: (a, 0)),
                pl.BlockSpec((k, n), lambda a: (0, 0)),
                pl.BlockSpec((n,), lambda a: (0,)),
            ],
            out_specs=pl.BlockSpec((bm, n), lambda a: (a, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_fused_swiglu_down_m{m}_k{k}_n{n}_b{bm}",
    )


@functools.cache
def _build_v6e_fused_int8_prefill(
    m: int, k: int, n: int, bm: int, bn: int, out_dtype: jnp.dtype
):
    grid_m = m // bm
    grid_n = n // bn
    if grid_n == 1:
        return pl.pallas_call(
            _fused_prefill_kernel_single_n,
            out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(grid_m,),
                in_specs=[
                    pl.BlockSpec((bm, k), lambda a: (a, 0)),
                    pl.BlockSpec((k, n), lambda a: (0, 0)),
                    pl.BlockSpec((n,), lambda a: (0,)),
                ],
                out_specs=pl.BlockSpec((bm, n), lambda a: (a, 0)),
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
            ),
            name=f"v6e_fused_int8_1n_m{m}_k{k}_n{n}_b{bm}",
        )
    kern = functools.partial(_fused_prefill_kernel_multi_n, bn=bn)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(grid_m, grid_n),
            in_specs=[
                pl.BlockSpec((bm, k), lambda a, b: (a, 0)),
                pl.BlockSpec((k, bn), lambda a, b: (0, b)),
                pl.BlockSpec((n,), lambda a, b: (0,)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda a, b: (a, b)),
            scratch_shapes=[
                pltpu.VMEM((bm, k), jnp.int8),
                pltpu.VMEM((bm, 1), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_fused_int8_mn_m{m}_k{k}_n{n}_b{bm}_{bn}",
    )


@functools.cache
def _build_v6e_fused_int8_prefill_zeroslice(
    m_full: int, k: int, n: int, bm: int, out_dtype: jnp.dtype
):
    m_half = m_full // 2
    nb = m_half // bm
    return pl.pallas_call(
        _fused_prefill_kernel_single_n_zs,
        out_shape=jax.ShapeDtypeStruct((m_half, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((k, n), lambda i, h: (0, 0)),
                pl.BlockSpec((n,), lambda i, h: (0,)),
            ],
            out_specs=pl.BlockSpec((bm, n), lambda i, h: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_fused_int8_zs_1n_m{m_full}_k{k}_n{n}_b{bm}",
    )


def _v6e_fused_int8_prefill_zeroslice_jax(
    x_full: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    half_idx: jax.Array,
) -> jax.Array:
    """Zero-slice TP=2 half-batch W-pinned INT8 prefill consuming full [M, K] input."""
    m_full, k = x_full.shape
    assert m_full % 2 == 0 and w_q.shape[0] == k
    m_half = m_full // 2
    n = w_q.shape[1]
    if (
        w_q.dtype == jnp.int8
        and len(w_s.shape) == 1
        and pltpu.get_tpu_info().generation == 6
    ):
        tiles = _resolve_v6e_fused_prefill_tiles(m_half, k, n)
        if tiles is not None and tiles[1] == n:
            bm = tiles[0]
            logger.info_once(
                "Using v6e zero-slice fused INT8 prefill Pallas kernel for "
                "(m_full=%d -> m_half=%d, k=%d, n=%d) with bm=%d.",
                m_full,
                m_half,
                k,
                n,
                bm,
            )
            return _build_v6e_fused_int8_prefill_zeroslice(
                m_full, k, n, bm, x_full.dtype
            )(
                half_idx.reshape(1).astype(jnp.int32),
                x_full,
                w_q,
                w_s.astype(jnp.float32),
            )
    x_half = jnp.take(x_full.reshape(2, m_half, k), half_idx.reshape(()), axis=0)
    return _quantized_matmul_jax(x_half, w_q, w_s, w8a16_max_rows=0)


_v6e_fused_int8_prefill_zeroslice_op: Callable | None = None
_v6e_fused_int8_prefill_zeroslice_op_lock = Lock()


def get_v6e_fused_int8_prefill_zeroslice_op() -> Callable:
    """Return cached `pallas.jax_op` for zero-slice TP=2 half-batch INT8 prefill."""
    global _v6e_fused_int8_prefill_zeroslice_op
    if _v6e_fused_int8_prefill_zeroslice_op is not None:
        return _v6e_fused_int8_prefill_zeroslice_op
    with _v6e_fused_int8_prefill_zeroslice_op_lock:
        if _v6e_fused_int8_prefill_zeroslice_op is not None:
            return _v6e_fused_int8_prefill_zeroslice_op
        op = pallas.jax_op(
            "pallas::v6e_fused_int8_prefill_zeroslice",
            _v6e_fused_int8_prefill_zeroslice_jax,
        )

        def _fake_fused_zs(
            x_full: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
            half_idx: torch.Tensor,
        ):
            del w_s, half_idx
            return torch.empty(
                (x_full.shape[0] // 2, w_q.shape[-1]),
                dtype=x_full.dtype,
                device=x_full.device,
            )

        op.register_fake(_fake_fused_zs)
        _v6e_fused_int8_prefill_zeroslice_op = op
        return op


def _get_x_q_dtype(w_q_dtype: jnp.dtype) -> jnp.dtype:
    """Return the activation quant dtype paired with a given weight dtype.

    Integer weights pair with int8 activations; floating-point (FP8) weights
    pair with float8_e4m3fn activations.
    """
    if jnp.issubdtype(w_q_dtype, jnp.integer):
        return jnp.int8
    if jnp.issubdtype(w_q_dtype, jnp.floating):
        return jnp.float8_e4m3fn
    raise ValueError(f"Unsupported quantized dtype: {w_q_dtype}")


def _quantized_matmul_jax(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """FP8 dense matmul on the canonical (k, n) weight layout.

    `w_q` is `[n_in, n_out]`, so this is a plain `(m, k) @ (k, n)` contraction
    rather than the `(m, k) @ (n, k).T` the N-major layout forced. The
    blockwise path routes through `gmm_v2` (single group), which consumes a
    K-major rhs natively; the per-channel path uses the shared
    `xla_quantized_matmul`, which takes the same (k, n) layout.
    """
    if x.shape[1] != w_q.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[1]} must match weight hidden dim "
            f"{w_q.shape[0]}."
        )
    if len(w_s.shape) == 4:
        k_dim, n_out = w_q.shape
        _, sharded_num_blocks, mid, scale_n_out = w_s.shape
        if mid != 1:
            raise ValueError(
                f"Blockwise weight scale axis 2 must be 1, got {w_s.shape=}"
            )
        if scale_n_out != n_out:
            raise ValueError(
                f"Blockwise weight scale output dim {scale_n_out} must match "
                f"weight output dim {n_out}."
            )
        if sharded_num_blocks <= 0 or k_dim % sharded_num_blocks != 0:
            raise ValueError(
                f"Input hidden dim {k_dim} must be divisible by block scale "
                f"count {sharded_num_blocks}."
            )
        return gmm_v2(
            lhs=x,
            rhs=w_q[None],  # [n_in, n_out] -> [1, n_in, n_out]
            group_sizes=jnp.array([x.shape[0]], dtype=jnp.int32),
            rhs_scale=w_s,
            group_offset=jnp.array([0], dtype=jnp.int32),
            preferred_element_type=x.dtype,
            maybe_quantize_lhs=True,
            zero_initialize=True,
        )
    # Rows is static at trace time, so each token bucket picks one path.
    # W8A16 is faster than W8A8 on v6e for int8 weights at M <= 256.
    rows = x.shape[0]
    use_w8a16 = 0 < rows <= w8a16_max_rows and (
        jnp.issubdtype(w_q.dtype, jnp.floating) or w_q.dtype == jnp.int8
    )
    if use_w8a16:
        # Logged at trace time, so absent when executables load from the
        # compile cache.
        logger.info_once(
            "FP8 dense linears use W8A16 (bf16 activations) for the %d-row "
            "token bucket (TPU_FP8_LINEAR_W8A16_MAX_ROWS=%d).",
            rows,
            w8a16_max_rows,
        )
    elif (
        envs.TPU_V6E_FUSED_INT8_PREFILL
        and w_q.dtype == jnp.int8
        and len(w_s.shape) == 1
        and pltpu.get_tpu_info().generation == 6
    ):
        tiles = _resolve_v6e_fused_prefill_tiles(rows, w_q.shape[0], w_q.shape[1])
        if tiles is not None:
            bm, bn = tiles
            logger.info_once(
                "Using v6e fused INT8 prefill Pallas kernel for (%d, %d, %d) "
                "with bm=%d, bn=%d.",
                rows,
                w_q.shape[0],
                w_q.shape[1],
                bm,
                bn,
            )
            return _build_v6e_fused_int8_prefill(
                rows, w_q.shape[0], w_q.shape[1], bm, bn, x.dtype
            )(x, w_q, w_s.astype(jnp.float32))
    return xla_quantized_matmul(x, w_q, w_s, quantize_activation=not use_w8a16)


def _prequant_v6e_kernel_single_n(xq_ref, xs_ref, w_ref, sw_ref, o_ref):
    """W-pinned INT8 pre-quantized matmul kernel for v6e ring-prefill qkv_proj."""
    dot_i32 = jax.lax.dot_general(
        xq_ref[...],
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    sx = xs_ref[...][0, :, None]
    o_ref[...] = (dot_i32.astype(jnp.float32) * sx * sw_ref[...][None, :]).astype(
        o_ref.dtype
    )


@functools.cache
def _build_v6e_prequant_matmul(m: int, k: int, n: int, bm: int, out_dtype: jnp.dtype):
    return pl.pallas_call(
        _prequant_v6e_kernel_single_n,
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda a: (a, 0)),
                pl.BlockSpec((1, bm), lambda a: (0, a)),
                pl.BlockSpec((k, n), lambda a: (0, 0)),
                pl.BlockSpec((n,), lambda a: (0,)),
            ],
            out_specs=pl.BlockSpec((bm, n), lambda a: (a, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_prequant_1n_m{m}_k{k}_n{n}_b{bm}",
    )


def _prequantized_matmul_jax(
    x_q: jax.Array,
    x_s: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
) -> jax.Array:
    """Per-row pre-quantized INT8/FP8 matmul on canonical (k, n) weights."""
    m, k = x_q.shape
    n = w_q.shape[1]
    if (
        envs.TPU_V6E_FUSED_INT8_PREFILL
        and m >= 512
        and x_q.dtype == jnp.int8
        and w_q.dtype == jnp.int8
        and len(w_s.shape) == 1
        and (k, n) in ((5120, 2560), (2048, 5120))
        and pltpu.get_tpu_info().generation == 6
    ):
        bm = next((b for b in (384, 256, 128) if b <= m and m % b == 0), None)
        if bm is not None:
            logger.info_once(
                "Using v6e W-pinned prequant INT8 Pallas kernel for (%d, %d, %d) "
                "with bm=%d.",
                m,
                k,
                n,
                bm,
            )
            xs1 = x_s.astype(jnp.float32).reshape(1, m)
            return _build_v6e_prequant_matmul(m, k, n, bm, jnp.bfloat16)(
                x_q, xs1, w_q, w_s.astype(jnp.float32)
            )
    acc_dtype = jnp.int32 if jnp.issubdtype(w_q.dtype, jnp.integer) else jnp.float32
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=acc_dtype,
    ).astype(jnp.float32)
    out = out * x_s.astype(jnp.float32) * w_s.astype(jnp.float32).reshape(1, -1)
    return out.astype(jnp.bfloat16)


def _fused_swiglu_down_jax(
    gu: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """Fused SwiGLU + INT8 down_proj.

    Dispatches W-pinned Pallas kernels for v6e prefill shapes, and bf16-rounded
    SwiGLU + W8A16/W8A8 matmul for decode and other shapes.
    """
    m, k, n = gu.shape[0], w_q.shape[0], w_q.shape[1]
    if (
        m >= 512
        and m % 256 == 0
        and w_q.dtype == jnp.int8
        and len(w_s.shape) == 1
        and (k, n) == (6400, 5120)
        and pltpu.get_tpu_info().generation == 6
    ):
        logger.info_once(
            "Using v6e fused SwiGLU+INT8+down_proj Pallas kernel for (%d, %d, %d) "
            "with bm=256.",
            m,
            k,
            n,
        )
        return _build_v6e_fused_swiglu_down(m, k, n, 256, gu.dtype)(
            gu, w_q, w_s.astype(jnp.float32)
        )
    if (
        m >= 512
        and m % 128 == 0
        and w_q.dtype == jnp.int8
        and len(w_s.shape) == 1
        and (k, n) == (12800, 5120)
        and pltpu.get_tpu_info().generation == 6
    ):
        bm = 256 if m % 256 == 0 else 128
        logger.info_once(
            "Using v6e 2-half fused SwiGLU+INT8+down_proj Pallas kernel for "
            "(%d, %d, %d) with bm=%d.",
            m,
            k,
            n,
            bm,
        )
        ws_f32 = w_s.astype(jnp.float32)
        out0 = _build_v6e_fused_swiglu_down_half(m, 6400, n, bm, 0, gu.dtype)(
            gu, gu, w_q, ws_f32
        )
        out1 = _build_v6e_fused_swiglu_down_half(m, 6400, n, bm, 1, gu.dtype)(
            gu, gu, w_q, ws_f32
        )
        return (out0.astype(jnp.float32) + out1.astype(jnp.float32)).astype(gu.dtype)
    gate = gu[:, :k]
    up = gu[:, k:]
    act = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
    return _quantized_matmul_jax(act, w_q, w_s, w8a16_max_rows)


_fused_swiglu_down_kernel_op: Callable | None = None
_fused_swiglu_down_kernel_op_lock = Lock()


def get_fused_swiglu_down_op() -> Callable:
    """Return cached `pallas.jax_op` for fused SwiGLU + INT8 quant + down_proj."""
    global _fused_swiglu_down_kernel_op
    if _fused_swiglu_down_kernel_op is not None:
        return _fused_swiglu_down_kernel_op
    with _fused_swiglu_down_kernel_op_lock:
        if _fused_swiglu_down_kernel_op is not None:
            return _fused_swiglu_down_kernel_op
        op = pallas.jax_op("pallas::v6e_fused_swiglu_down", _fused_swiglu_down_jax)

        def _fake_fused_swiglu_down(
            gu: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
            w8a16_max_rows: int = 0,
        ):
            del w_s, w8a16_max_rows
            return torch.empty(
                gu.shape[0], w_q.shape[-1], dtype=gu.dtype, device=gu.device
            )

        op.register_fake(_fake_fused_swiglu_down)
        _fused_swiglu_down_kernel_op = op
        return op


def fused_swiglu_down_proj(
    gu: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    """Torch entry point for fused SwiGLU + INT8 quant + W-pinned down_proj."""
    orig_out_shape = (*gu.shape[:-1], w_q.shape[-1])
    gu_2d = gu.reshape(-1, gu.shape[-1])
    out_2d = get_fused_swiglu_down_op()(gu_2d, w_q, w_s, w8a16_max_rows)
    return out_2d.reshape(orig_out_shape)


_prequantized_matmul_kernel_op: Callable | None = None
_prequantized_matmul_kernel_op_lock = Lock()


def get_prequantized_matmul_op() -> Callable:
    """Return cached `pallas.jax_op` for pre-quantized `(x_q, x_s) @ (w_q, w_s)`."""
    global _prequantized_matmul_kernel_op
    if _prequantized_matmul_kernel_op is not None:
        return _prequantized_matmul_kernel_op

    with _prequantized_matmul_kernel_op_lock:
        if _prequantized_matmul_kernel_op is not None:
            return _prequantized_matmul_kernel_op

        op = pallas.jax_op(
            "pallas::prequantized_matmul_kernel", _prequantized_matmul_jax
        )

        def _fake_prequantized_matmul(
            x_q: torch.Tensor,
            x_s: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
        ):
            del x_s, w_s
            return torch.empty(
                x_q.shape[0], w_q.shape[-1], dtype=torch.bfloat16, device=x_q.device
            )

        op.register_fake(_fake_prequantized_matmul)
        _prequantized_matmul_kernel_op = op
        return op


def _v6e_wpinned_gu_swiglu_q1280_dual_kernel(
    xq_ref, xs_ref, wg_ref, wu_ref, swg_ref, swu_ref, o_q_ref, o_s_ref
):
    """W-pinned bn=2560 gate_up+SwiGLU, writing two 1280-column q1280 INT8 groups."""
    xq = xq_ref[...]
    sx = xs_ref[...][0, :, None]
    dn = (((1,), (0,)), ((), ()))
    for h in range(2):
        sl = slice(h * 1280, (h + 1) * 1280)
        g_i32 = jax.lax.dot_general(
            xq, wg_ref[:, sl], dn, preferred_element_type=jnp.int32
        )
        g_bf16 = (g_i32.astype(jnp.float32) * sx * swg_ref[:, sl]).astype(jnp.bfloat16)
        g_silu = jax.nn.silu(g_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
        u_i32 = jax.lax.dot_general(
            xq, wu_ref[:, sl], dn, preferred_element_type=jnp.int32
        )
        u_bf16 = (u_i32.astype(jnp.float32) * sx * swu_ref[:, sl]).astype(jnp.bfloat16)
        act_f32 = (g_silu * u_bf16).astype(jnp.float32)
        amax = jnp.max(jnp.abs(act_f32), axis=1)
        zero = amax == 0.0
        s = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
        s_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
        q = jnp.clip(jnp.round(act_f32 * s_inv[:, None]), -127.0, 127.0).astype(
            jnp.int8
        )
        o_q_ref[:, sl] = q
        o_s_ref[h * 8 : (h + 1) * 8, :] = jnp.broadcast_to(s[None, :], (8, s.shape[0]))


@functools.cache
def _build_v6e_wpinned_gu_swiglu_q1280(
    m: int, k: int, n_gu: int, bm: int = 384, bn_tile: int = 2560
):
    """W-pinned gate_up+SwiGLU+q1280, grid (n_tiles outer, m inner), ~35 MiB VMEM."""
    n_half = n_gu // 2
    n_tiles = n_half // bn_tile
    n_groups = n_half // 1280
    return pl.pallas_call(
        _v6e_wpinned_gu_swiglu_q1280_dual_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, n_half), jnp.int8),
            jax.ShapeDtypeStruct((n_groups * 8, m), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_tiles, m // bm),
            in_specs=[
                pl.BlockSpec((bm, k), lambda in_, im: (im, 0)),
                pl.BlockSpec((1, bm), lambda in_, im: (0, im)),
                pl.BlockSpec((k, bn_tile), lambda in_, im: (0, in_)),
                pl.BlockSpec((k, bn_tile), lambda in_, im: (0, in_ + n_tiles)),
                pl.BlockSpec((1, bn_tile), lambda in_, im: (0, in_)),
                pl.BlockSpec((1, bn_tile), lambda in_, im: (0, in_ + n_tiles)),
            ],
            out_specs=(
                pl.BlockSpec((bm, bn_tile), lambda in_, im: (im, in_)),
                pl.BlockSpec((16, bm), lambda in_, im: (in_, im)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_wpinned_gu_q1280_m{m}_k{k}_nh{n_half}_bm{bm}_bn{bn_tile}",
    )


def _v6e_wpinned_dn_q1280_kernel(
    xq_ref, xs_ref, w_ref, sw_ref, o_ref, *, num_groups: int, bk: int
):
    """W-pinned N-outer q1280 down_proj; full K per block, no K grid (~52 MiB VMEM)."""
    xs_all = xs_ref[...]  # (num_groups * 8, bm) fp32
    dn = (((1,), (0,)), ((), ()))
    acc = None
    for g in range(num_groups):
        s_g = xs_all[g * 8, :][:, None]  # (bm, 1) fp32
        sl = slice(g * bk, (g + 1) * bk)
        dot_g = (
            jax.lax.dot_general(
                xq_ref[:, sl], w_ref[sl, :], dn, preferred_element_type=jnp.int32
            ).astype(jnp.float32)
            * s_g
        )
        acc = dot_g if acc is None else (acc + dot_g)
    o_ref[...] = (acc * sw_ref[...]).astype(o_ref.dtype)


@functools.cache
def _build_v6e_wpinned_dn_q1280(
    m: int,
    k_total: int,
    n: int,
    bm: int = 384,
    bn_dn: int = 2560,
    bk: int = 1280,
    out_dtype=jnp.bfloat16,
):
    """W-pinned (n_tiles=2 outer, m inner) down_proj (~52.1 MiB VMEM < 64 MiB)."""
    num_groups = k_total // bk
    n_tiles = n // bn_dn
    return pl.pallas_call(
        functools.partial(_v6e_wpinned_dn_q1280_kernel, num_groups=num_groups, bk=bk),
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_tiles, m // bm),
            in_specs=[
                pl.BlockSpec((bm, k_total), lambda in_, im: (im, 0)),
                pl.BlockSpec((num_groups * 8, bm), lambda in_, im: (0, im)),
                pl.BlockSpec((k_total, bn_dn), lambda in_, im: (0, in_)),
                pl.BlockSpec((1, bn_dn), lambda in_, im: (0, in_)),
            ],
            out_specs=pl.BlockSpec((bm, bn_dn), lambda in_, im: (im, in_)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_wpinned_dn_q1280_m{m}_k{k_total}_n{n}_bm{bm}_bn{bn_dn}",
    )


def _v6e_prequant_int8_mlp_q1280_jax(
    x_q: jax.Array,
    x_s: jax.Array,
    w_gu: jax.Array,
    sw_gu: jax.Array,
    w_dn: jax.Array,
    sw_dn: jax.Array,
) -> jax.Array:
    """2-kernel pure-INT8 fused MLP: prequant gate_up+SwiGLU+q1280 -> down_proj.

    Consumes the canonical (k, n) int8 gate_up_proj and down_proj weights as-is,
    so the W8A16 decode buckets share the same weights. With
    TPU_V6E_FUSED_INT8_MLP_V2=1, uses N-outer W-pinned bm=384 grids (35 MiB gu /
    52.1 MiB dn of 64 MiB scoped VMEM, weights read once); otherwise falls back
    to the prequantized matmul + fused SwiGLU down_proj path.
    """
    m, k = x_q.shape
    n_gu = w_gu.shape[1]
    n_half = n_gu // 2
    n_dn = w_dn.shape[1]
    bn_half = 1280
    if (
        envs.TPU_V6E_FUSED_INT8_MLP_V2
        and m >= 384
        and m % 128 == 0
        and x_q.dtype == jnp.int8
        and w_gu.dtype == jnp.int8
        and w_dn.dtype == jnp.int8
        and len(sw_gu.shape) == 1
        and len(sw_dn.shape) == 1
        and n_half == w_dn.shape[0]
        and n_half == 12800
        and n_dn == 5120
        and k % 128 == 0
        and pltpu.get_tpu_info().generation == 6
    ):
        bm = next((b for b in (384, 256, 128) if b <= m and m % b == 0), None)
        if bm is not None:
            bn_dn_v2 = 1280
            logger.info_once(
                "Using v6e W-pinned 2-kernel INT8 MLP for m=%d, k=%d, n_half=%d, "
                "n_dn=%d with bm=%d (bn_gu=2560/q1280, bn_dn=%d).",
                m,
                k,
                n_half,
                n_dn,
                bm,
                bn_dn_v2,
            )
            xs1 = x_s.astype(jnp.float32).reshape(1, m)
            sw_gu_2d = sw_gu.astype(jnp.float32).reshape(1, -1)
            sw_dn_2d = sw_dn.astype(jnp.float32).reshape(1, -1)
            act_q, act_s_2d = _build_v6e_wpinned_gu_swiglu_q1280(m, k, n_gu, bm, 2560)(
                x_q, xs1, w_gu, w_gu, sw_gu_2d, sw_gu_2d
            )
            return _build_v6e_wpinned_dn_q1280(
                m, n_half, n_dn, bm, bn_dn_v2, bn_half, jnp.bfloat16
            )(act_q, act_s_2d, w_dn, sw_dn_2d)
    gu_out = _prequantized_matmul_jax(x_q, x_s, w_gu, sw_gu)
    return _fused_swiglu_down_jax(gu_out, w_dn, sw_dn, 0)


def _v6e_wpinned_gu_swiglu_q1280_ring_kernel(
    xq_ref,
    xs_ref,
    wg_ref,
    wu_ref,
    swg_ref,
    swu_ref,
    o_q_ref,
    o_s_ref,
    *,
    bm: int,
):
    """W-pinned gate_up+SwiGLU+q1280 kernel with reduced VALU work.

    Factors the strictly-positive per-row activation scale ``sx_row`` out of the
    up-projection and the absmax quantizer, drops intermediate f32<->bf16 casts,
    and sub-tiles M in 128-row slices to reduce vreg pressure vs full bm=384.
    """
    xs_full = xs_ref[...][0, :]
    dn = (((1,), (0,)), ((), ()))
    sub_m = 128 if bm >= 128 and bm % 128 == 0 else bm
    for h in range(2):
        sl = slice(h * 1280, (h + 1) * 1280)
        swg = swg_ref[:, sl]
        swu = swu_ref[:, sl]
        for sm in range(bm // sub_m):
            ms = slice(sm * sub_m, (sm + 1) * sub_m)
            xq_m = xq_ref[ms, :]
            sx_row = xs_full[ms]
            sx_m = sx_row[:, None]
            g_i32 = jax.lax.dot_general(
                xq_m, wg_ref[:, sl], dn, preferred_element_type=jnp.int32
            )
            g_f32 = g_i32.astype(jnp.float32) * sx_m * swg
            g_silu = jax.nn.silu(g_f32)
            u_i32 = jax.lax.dot_general(
                xq_m, wu_ref[:, sl], dn, preferred_element_type=jnp.int32
            )
            act_unscaled = g_silu * (u_i32.astype(jnp.float32) * swu)
            amax = jnp.max(jnp.abs(act_unscaled), axis=1)
            zero = amax == 0.0
            s = jnp.where(
                zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0) * sx_row
            )
            s_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
            o_q_ref[ms, sl] = jnp.clip(
                jnp.round(act_unscaled * s_inv[:, None]), -127.0, 127.0
            ).astype(jnp.int8)
            o_s_ref[h * 8 : (h + 1) * 8, ms] = jnp.broadcast_to(s[None, :], (8, sub_m))


def _v6e_wpinned_gu_swiglu_q1280_ring_zs_kernel(
    half_ref,
    xq_ref,
    xs_ref,
    wg_ref,
    wu_ref,
    swg_ref,
    swu_ref,
    o_q_ref,
    o_s_ref,
    *,
    bm: int,
):
    """Zero-slice gu_v8: indexes full [M, K] ag_q / [1, M] ag_s via scalar prefetch."""
    del half_ref  # Used only by BlockSpec index lambda via scalar prefetch.
    _v6e_wpinned_gu_swiglu_q1280_ring_kernel(
        xq_ref,
        xs_ref,
        wg_ref,
        wu_ref,
        swg_ref,
        swu_ref,
        o_q_ref,
        o_s_ref,
        bm=bm,
    )


@functools.cache
def _build_v6e_wpinned_gu_swiglu_q1280_ring(
    m: int, k: int, n_gu: int, bm: int = 384, bn_tile: int = 2560
):
    n_half = n_gu // 2
    n_tiles = n_half // bn_tile
    n_groups = n_half // 1280
    return pl.pallas_call(
        functools.partial(_v6e_wpinned_gu_swiglu_q1280_ring_kernel, bm=bm),
        out_shape=(
            jax.ShapeDtypeStruct((m, n_half), jnp.int8),
            jax.ShapeDtypeStruct((n_groups * 8, m), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_tiles, m // bm),
            in_specs=[
                pl.BlockSpec((bm, k), lambda in_, im: (im, 0)),
                pl.BlockSpec((1, bm), lambda in_, im: (0, im)),
                pl.BlockSpec((k, bn_tile), lambda in_, im: (0, in_)),
                pl.BlockSpec((k, bn_tile), lambda in_, im: (0, in_ + n_tiles)),
                pl.BlockSpec((1, bn_tile), lambda in_, im: (0, in_)),
                pl.BlockSpec((1, bn_tile), lambda in_, im: (0, in_ + n_tiles)),
            ],
            out_specs=(
                pl.BlockSpec((bm, bn_tile), lambda in_, im: (im, in_)),
                pl.BlockSpec((16, bm), lambda in_, im: (in_, im)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_wpinned_gu_q1280_ring_m{m}_k{k}_nh{n_half}_bm{bm}_bn{bn_tile}",
    )


@functools.cache
def _build_v6e_wpinned_gu_swiglu_q1280_ring_zs(
    m_full: int, k: int, n_gu: int, bm: int = 384, bn_tile: int = 2560
):
    m_half = m_full // 2
    nb = m_half // bm
    n_half = n_gu // 2
    n_tiles = n_half // bn_tile
    n_groups = n_half // 1280
    return pl.pallas_call(
        functools.partial(_v6e_wpinned_gu_swiglu_q1280_ring_zs_kernel, bm=bm),
        out_shape=(
            jax.ShapeDtypeStruct((m_half, n_half), jnp.int8),
            jax.ShapeDtypeStruct((n_groups * 8, m_half), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n_tiles, nb),
            in_specs=[
                pl.BlockSpec((bm, k), lambda in_, im, h: (im + h[0] * nb, 0)),
                pl.BlockSpec((1, bm), lambda in_, im, h: (0, im + h[0] * nb)),
                pl.BlockSpec((k, bn_tile), lambda in_, im, h: (0, in_)),
                pl.BlockSpec((k, bn_tile), lambda in_, im, h: (0, in_ + n_tiles)),
                pl.BlockSpec((1, bn_tile), lambda in_, im, h: (0, in_)),
                pl.BlockSpec((1, bn_tile), lambda in_, im, h: (0, in_ + n_tiles)),
            ],
            out_specs=(
                pl.BlockSpec((bm, bn_tile), lambda in_, im, h: (im, in_)),
                pl.BlockSpec((16, bm), lambda in_, im, h: (in_, im)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_wpinned_gu_q1280_ring_zs_m{m_full}_k{k}_nh{n_half}_bm{bm}_bn{bn_tile}",
    )


def _v6e_wpinned_dn_q1280_ring_kernel(
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    o_ref,
    *,
    num_groups: int,
    bk: int,
    bm: int,
    bn_dn: int,
):
    """Register-tiled (sub_m=128, sub_n=256) q1280 down_proj without vreg spills."""
    xs_all = xs_ref[...]
    dn = (((1,), (0,)), ((), ()))
    sub_m = 128 if bm >= 128 and bm % 128 == 0 else bm
    sub_n = 256 if bn_dn >= 256 and bn_dn % 256 == 0 else bn_dn
    for sm in range(bm // sub_m):
        ms = slice(sm * sub_m, (sm + 1) * sub_m)
        for sn in range(bn_dn // sub_n):
            ns = slice(sn * sub_n, (sn + 1) * sub_n)
            acc = None
            for g in range(num_groups):
                s_g = xs_all[g * 8, ms][:, None]
                ks = slice(g * bk, (g + 1) * bk)
                dot_g = (
                    jax.lax.dot_general(
                        xq_ref[ms, ks],
                        w_ref[ks, ns],
                        dn,
                        preferred_element_type=jnp.int32,
                    ).astype(jnp.float32)
                    * s_g
                )
                acc = dot_g if acc is None else (acc + dot_g)
            o_ref[ms, ns] = (acc * sw_ref[:, ns]).astype(o_ref.dtype)


@functools.cache
def _build_v6e_wpinned_dn_q1280_ring(
    m: int,
    k_total: int,
    n: int,
    bm: int = 640,
    bn_dn: int = 1280,
    bk: int = 1280,
    out_dtype=jnp.bfloat16,
):
    """Register-tiled W-pinned q1280 down_proj (bm=640, sub 128x256, ~53 MiB VMEM)."""
    num_groups = k_total // bk
    n_tiles = n // bn_dn
    return pl.pallas_call(
        functools.partial(
            _v6e_wpinned_dn_q1280_ring_kernel,
            num_groups=num_groups,
            bk=bk,
            bm=bm,
            bn_dn=bn_dn,
        ),
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_tiles, m // bm),
            in_specs=[
                pl.BlockSpec((bm, k_total), lambda in_, im: (im, 0)),
                pl.BlockSpec((num_groups * 8, bm), lambda in_, im: (0, im)),
                pl.BlockSpec((k_total, bn_dn), lambda in_, im: (0, in_)),
                pl.BlockSpec((1, bn_dn), lambda in_, im: (0, in_)),
            ],
            out_specs=pl.BlockSpec((bm, bn_dn), lambda in_, im: (im, in_)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_V6E_FUSED_PREFILL_VMEM_LIMIT,
        ),
        name=f"v6e_wpinned_dn_q1280_ring_m{m}_k{k_total}_n{n}_bm{bm}_bn{bn_dn}",
    )


def _v6e_prequant_gu_q1280_ring_jax(
    x_q: jax.Array,
    x_s: jax.Array,
    w_gu: jax.Array,
    sw_gu: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    m, k = x_q.shape
    n_gu = w_gu.shape[1]
    bm = next((b for b in (768, 640, 512, 384, 256, 128) if b <= m and m % b == 0), 128)
    logger.info_once(
        "Using v6e split-ring sub_m=128 gu_v8+SwiGLU+q1280 Pallas kernel for "
        "m=%d, k=%d, n_gu=%d with bm=%d, bn_tile=2560.",
        m,
        k,
        n_gu,
        bm,
    )
    xs1 = x_s.astype(jnp.float32).reshape(1, m)
    sw_gu_2d = sw_gu.astype(jnp.float32).reshape(1, -1)
    return _build_v6e_wpinned_gu_swiglu_q1280_ring(m, k, n_gu, bm, 2560)(
        x_q, xs1, w_gu, w_gu, sw_gu_2d, sw_gu_2d
    )


def _v6e_prequant_gu_q1280_ring_zs_jax(
    ag_q: jax.Array,
    ag_s: jax.Array,
    w_gu: jax.Array,
    sw_gu: jax.Array,
    half_idx: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    m_full, k = ag_q.shape
    assert m_full % 2 == 0
    m_half = m_full // 2
    n_gu = w_gu.shape[1]
    bm = next((b for b in (768, 640, 512, 384, 256, 128) if b <= m_half and m_half % b == 0), 128)
    logger.info_once(
        "Using v6e zero-slice sub_m=128 gu_v8_zs+SwiGLU+q1280 Pallas kernel for "
        "m_full=%d -> m_half=%d, k=%d, n_gu=%d with bm=%d, bn_tile=2560.",
        m_full,
        m_half,
        k,
        n_gu,
        bm,
    )
    xs1 = ag_s.astype(jnp.float32).reshape(1, m_full)
    sw_gu_2d = sw_gu.astype(jnp.float32).reshape(1, -1)
    return _build_v6e_wpinned_gu_swiglu_q1280_ring_zs(m_full, k, n_gu, bm, 2560)(
        half_idx.reshape(1).astype(jnp.int32),
        ag_q,
        xs1,
        w_gu,
        w_gu,
        sw_gu_2d,
        sw_gu_2d,
    )


def _v6e_prequant_dn_q1280_ring_jax(
    act_q: jax.Array,
    act_s: jax.Array,
    w_dn: jax.Array,
    sw_dn: jax.Array,
) -> jax.Array:
    m, k_total = act_q.shape
    n_dn = w_dn.shape[1]
    bm = next((b for b in (640, 384, 256, 128) if b <= m and m % b == 0), 128)
    logger.info_once(
        "Using v6e split-ring register-tiled dn_v8_q1280 Pallas kernel for "
        "m=%d, k=%d, n=%d with bm=%d (sub_m=128, sub_n=256), bn_dn=1280.",
        m,
        k_total,
        n_dn,
        bm,
    )
    sw_dn_2d = sw_dn.astype(jnp.float32).reshape(1, -1)
    return _build_v6e_wpinned_dn_q1280_ring(
        m, k_total, n_dn, bm, 1280, 1280, jnp.bfloat16
    )(act_q, act_s, w_dn, sw_dn_2d)


_v6e_prequant_gu_q1280_ring_op: Callable | None = None
_v6e_prequant_gu_q1280_ring_op_lock = Lock()
_v6e_prequant_gu_q1280_ring_zs_op: Callable | None = None
_v6e_prequant_gu_q1280_ring_zs_op_lock = Lock()
_v6e_prequant_dn_q1280_ring_op: Callable | None = None
_v6e_prequant_dn_q1280_ring_op_lock = Lock()


def get_v6e_prequant_gu_q1280_ring_op() -> Callable:
    """Return cached `pallas.jax_op` for sub_m=128 gu_v8+SwiGLU+q1280."""
    global _v6e_prequant_gu_q1280_ring_op
    if _v6e_prequant_gu_q1280_ring_op is not None:
        return _v6e_prequant_gu_q1280_ring_op
    with _v6e_prequant_gu_q1280_ring_op_lock:
        if _v6e_prequant_gu_q1280_ring_op is not None:
            return _v6e_prequant_gu_q1280_ring_op
        op = pallas.jax_op(
            "pallas::v6e_prequant_gu_q1280_ring", _v6e_prequant_gu_q1280_ring_jax
        )

        def _fake_gu_v8(
            x_q: torch.Tensor,
            x_s: torch.Tensor,
            w_gu: torch.Tensor,
            sw_gu: torch.Tensor,
        ):
            del x_s, sw_gu
            n_half = w_gu.shape[-1] // 2
            n_groups = n_half // 1280
            return (
                torch.empty(
                    (x_q.shape[0], n_half), dtype=torch.int8, device=x_q.device
                ),
                torch.empty(
                    (n_groups * 8, x_q.shape[0]),
                    dtype=torch.float32,
                    device=x_q.device,
                ),
            )

        op.register_fake(_fake_gu_v8)
        _v6e_prequant_gu_q1280_ring_op = op
        return op


def get_v6e_prequant_gu_q1280_ring_zs_op() -> Callable:
    """Return cached `pallas.jax_op` for zero-slice peer gu_v8+SwiGLU+q1280."""
    global _v6e_prequant_gu_q1280_ring_zs_op
    if _v6e_prequant_gu_q1280_ring_zs_op is not None:
        return _v6e_prequant_gu_q1280_ring_zs_op
    with _v6e_prequant_gu_q1280_ring_zs_op_lock:
        if _v6e_prequant_gu_q1280_ring_zs_op is not None:
            return _v6e_prequant_gu_q1280_ring_zs_op
        op = pallas.jax_op(
            "pallas::v6e_prequant_gu_q1280_ring_zs", _v6e_prequant_gu_q1280_ring_zs_jax
        )

        def _fake_gu_v8_zs(
            ag_q: torch.Tensor,
            ag_s: torch.Tensor,
            w_gu: torch.Tensor,
            sw_gu: torch.Tensor,
            half_idx: torch.Tensor,
        ):
            del ag_s, sw_gu, half_idx
            m_half = ag_q.shape[0] // 2
            n_half = w_gu.shape[-1] // 2
            n_groups = n_half // 1280
            return (
                torch.empty((m_half, n_half), dtype=torch.int8, device=ag_q.device),
                torch.empty(
                    (n_groups * 8, m_half),
                    dtype=torch.float32,
                    device=ag_q.device,
                ),
            )

        op.register_fake(_fake_gu_v8_zs)
        _v6e_prequant_gu_q1280_ring_zs_op = op
        return op


def get_v6e_prequant_dn_q1280_ring_op() -> Callable:
    """Return cached `pallas.jax_op` for register-tiled dn_v8_q1280."""
    global _v6e_prequant_dn_q1280_ring_op
    if _v6e_prequant_dn_q1280_ring_op is not None:
        return _v6e_prequant_dn_q1280_ring_op
    with _v6e_prequant_dn_q1280_ring_op_lock:
        if _v6e_prequant_dn_q1280_ring_op is not None:
            return _v6e_prequant_dn_q1280_ring_op
        op = pallas.jax_op(
            "pallas::v6e_prequant_dn_q1280_ring", _v6e_prequant_dn_q1280_ring_jax
        )

        def _fake_dn_v8(
            act_q: torch.Tensor,
            act_s: torch.Tensor,
            w_dn: torch.Tensor,
            sw_dn: torch.Tensor,
        ):
            del act_s, sw_dn
            return torch.empty(
                (act_q.shape[0], w_dn.shape[-1]),
                dtype=torch.bfloat16,
                device=act_q.device,
            )

        op.register_fake(_fake_dn_v8)
        _v6e_prequant_dn_q1280_ring_op = op
        return op


_v6e_prequant_int8_mlp_q1280_op: Callable | None = None
_v6e_prequant_int8_mlp_q1280_op_lock = Lock()


def get_v6e_prequant_int8_mlp_q1280_op() -> Callable:
    """Return cached `pallas.jax_op` for the 2-kernel INT8 fused q1280 MLP."""
    global _v6e_prequant_int8_mlp_q1280_op
    if _v6e_prequant_int8_mlp_q1280_op is not None:
        return _v6e_prequant_int8_mlp_q1280_op
    with _v6e_prequant_int8_mlp_q1280_op_lock:
        if _v6e_prequant_int8_mlp_q1280_op is not None:
            return _v6e_prequant_int8_mlp_q1280_op
        op = pallas.jax_op(
            "pallas::v6e_prequant_int8_mlp_q1280", _v6e_prequant_int8_mlp_q1280_jax
        )

        def _fake_v6e_prequant_int8_mlp_q1280(
            x_q: torch.Tensor,
            x_s: torch.Tensor,
            w_gu: torch.Tensor,
            sw_gu: torch.Tensor,
            w_dn: torch.Tensor,
            sw_dn: torch.Tensor,
        ):
            del x_s, w_gu, sw_gu, sw_dn
            return torch.empty(
                x_q.shape[0], w_dn.shape[-1], dtype=torch.bfloat16, device=x_q.device
            )

        op.register_fake(_fake_v6e_prequant_int8_mlp_q1280)
        _v6e_prequant_int8_mlp_q1280_op = op
        return op


_quantized_matmul_kernel_op: Callable | None = None
_quantized_matmul_kernel_op_lock = Lock()


def _get_quantized_matmul_op() -> Callable:
    global _quantized_matmul_kernel_op
    if _quantized_matmul_kernel_op is not None:
        return _quantized_matmul_kernel_op

    with _quantized_matmul_kernel_op_lock:
        if _quantized_matmul_kernel_op is not None:
            return _quantized_matmul_kernel_op

        op = pallas.jax_op("pallas::quantized_matmul_kernel", _quantized_matmul_jax)

        def _fake_quantized_matmul(
            x: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
            w8a16_max_rows: int = 0,
        ):
            del w_s, w8a16_max_rows
            return torch.empty(
                x.shape[0], w_q.shape[-1], dtype=x.dtype, device=x.device
            )

        op.register_fake(_fake_quantized_matmul)
        _quantized_matmul_kernel_op = op
        return op


def quantized_matmul(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    """Torch entry point for the runtime FP8 dense-linear matmul.

    Reshapes `x` to 2-D, dispatches through a cached `pallas.jax_op`, and
    reshapes the output back. `w_q` is the canonical (k, n) layout
    `[n_in, n_out]`. The underlying JAX function picks `gmm_v2` when `w_s` is
    rank-4 `[1, n_in_blocks, 1, n_out]`, and the per-channel dot_general path
    when `w_s` is 1-D `[n_out]`.
    """
    if x.shape[-1] != w_q.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[-1]} must match weight hidden dim "
            f"{w_q.shape[0]}."
        )

    orig_out_shape = (*x.shape[:-1], w_q.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = _get_quantized_matmul_op()(x_2d, w_q, w_s, w8a16_max_rows)
    return out_2d.reshape(orig_out_shape)


def _quantized_matmul_fp4_jax(
    x: jax.Array, w_q: jax.Array, w_s: jax.Array
) -> jax.Array:
    """W4A16 dense matmul for NVFP4 weights via gmm_v2 (single group).

    `w_q` is the native fp4 weight in K-major layout [n_in, n_out] (unpacked at
    load); it only needs a leading group axis for the gmm_v2 rhs layout
    [1, n_in, n_out]. `w_s` is the fused fp32 block scale [1, num_blocks, 1,
    n_out]. gmm_v2 selects the regime from the block size: block-16 dequantizes
    the fp4 weight per block and keeps bf16 activations (W4A16).
    """
    rhs = w_q[None]  # [n_in, n_out] fp4 -> [1, n_in, n_out]
    return gmm_v2(
        lhs=x,
        rhs=rhs,
        group_sizes=jnp.array([x.shape[0]], dtype=jnp.int32),
        rhs_scale=w_s,
        group_offset=jnp.array([0], dtype=jnp.int32),
        preferred_element_type=x.dtype,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )


_quantized_matmul_fp4_op: Callable | None = None
_quantized_matmul_fp4_op_lock = Lock()


def _get_quantized_matmul_fp4_op() -> Callable:
    global _quantized_matmul_fp4_op
    if _quantized_matmul_fp4_op is not None:
        return _quantized_matmul_fp4_op

    with _quantized_matmul_fp4_op_lock:
        if _quantized_matmul_fp4_op is not None:
            return _quantized_matmul_fp4_op

        op = pallas.jax_op(
            "pallas::quantized_matmul_fp4_kernel", _quantized_matmul_fp4_jax
        )

        def _fake_quantized_matmul_fp4(
            x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
        ):
            del w_q  # output width is the logical n_out carried by the scale
            return torch.empty(
                x.shape[0], w_s.shape[-1], dtype=x.dtype, device=x.device
            )

        op.register_fake(_fake_quantized_matmul_fp4)
        _quantized_matmul_fp4_op = op
        return op


def quantized_matmul_fp4(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
) -> torch.Tensor:
    """Torch entry for the NVFP4 W4A16 dense-linear matmul.

    `w_q` is the native fp4 weight in K-major layout [n_in, n_out] (unpacked at
    load), stored as ``torch.float4_e2m1fn_x2`` (2 fp4 per byte, so its torch
    last dim is packed). The fused fp32 block scale `w_s` [1, num_blocks, 1,
    n_out] carries the logical output width.
    """
    orig_out_shape = (*x.shape[:-1], w_s.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = _get_quantized_matmul_fp4_op()(x_2d, w_q, w_s)
    return out_2d.reshape(orig_out_shape)


def sharded_quantized_matmul(
    x: jax.Array, w_q: jax.Array, w_s: jax.Array, mesh: Mesh, weight_sharding: P
):
    out_axis, in_axis = weight_sharding
    x_sharding = P(None, in_axis)
    scale_sharding = P(
        out_axis,
    )
    out_sharding = P(None, out_axis)

    x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, x_sharding))

    def wrapper(x, w_q, w_s):
        output = _quantized_matmul_jax(x, w_q, w_s)
        if in_axis:
            output = jax.lax.psum(output, axis_name=in_axis)
        return output

    return shard_map(
        wrapper,
        mesh=mesh,
        in_specs=(x_sharding, weight_sharding, scale_sharding),
        out_specs=(out_sharding),
        check_rep=False,
    )(x, w_q, w_s)


def reorder_concatenated_tensor_for_sharding(
    concatenated_tensor: jax.Array, split_sizes: list[int], n_shards: int, dim: int
):
    """
    Reorder a replicated concatenated tensor such that when sharded on multiple chips,
    each shard is a concatenation of the shards of the individual tensors.
    For example, let the concatenated_tensor be:
        AAAAAAAAAAAABBBBBBBBCCCC
            12 As     8 Bs  4 Cs
    and let the split_sizes = [12, 8, 4] and n_shards = 4.
    The output is:
        AAABBCAAABBCAAABBCAAABBC
    In other words, it reorders the input tensor into 4 segements, with each segment
    corresponding to a shard and being AAABBC.
    Args:
        concatenated_tensor: the tensor, concatenated on the dimension specified
            by `dim`.
        split_sizes: each individual tensor's size on the dimension specified by `dim`.
        n_shards: num of shards.
        dim: the dimension on which the concatenated_tensor is concatenated.
    """
    # Split the concatenated tensor into individual tensors.
    split_tensors = []
    start_offset = 0
    old_shape = concatenated_tensor.shape
    # New shape ensures each split_tensor[i] maps to a tensor in ith shards
    new_shape = old_shape[:dim] + (n_shards, -1) + old_shape[dim + 1 :]
    for split_size in split_sizes:
        split_tensor = jax.lax.slice_in_dim(
            concatenated_tensor, start_offset, start_offset + split_size, axis=dim
        )
        split_tensors.append(split_tensor.reshape(new_shape))
        start_offset += split_size
    # While maintaining 0th dim as a shard dim, we concatenate along 1th dim to
    # to create concatenated tnensor where 0th dim maps to shard dim.
    reordered_tensor = jnp.concatenate(split_tensors, axis=dim + 1)
    return reordered_tensor.reshape(old_shape)


def slice_sharded_tensor_for_concatenation(
    sharded_tensor: jax.Array, split_sizes: list[int], n_shards: int
):
    """
    Slice the input tensor which is sharded on multiple chips (on the last dim) into
    individual tensors with the same sharding.
    For example, let the sharded_tensor be:
        AAABBC | AAABBC | AAABBC | AAABBC
        Shard0   Shard1   Shard2   Shard3
    and let the split_sizes = [12, 8, 4] and n_shards = 4.
    The output is a list of 3 tensors:
         AAA   |  AAA   |  AAA   |  AAA
          BB   |   BB   |   BB   |   BB
           C   |    C   |    C   |    C
        Shard0   Shard1   Shard2   Shard3
    In other words, each individual tensor is a slice of the input tensor with the
    same sharding.
    Args:
        sharded_tensor: the input tensor, sharded on the last dim.
        split_sizes: each individual tensor's size on the last dim.
        n_shards: num of shards.
    """
    new_shape = sharded_tensor.shape[:-1] + (n_shards, -1)
    # New shape ensures each sharded_tensor[:, i] maps to a tensor in ith shards
    sharded_tensor = sharded_tensor.reshape(new_shape)

    split_tensors = []
    start_offset = 0
    for split_size in split_sizes:
        assert split_size % n_shards == 0
        sz = split_size // n_shards  # size of this split tensor per shard
        end_offset = start_offset + sz
        # Because we are slicing over last dim, sharding dim remains intact.
        # Therefore, splitting happens locally.
        split_tensor = sharded_tensor[..., start_offset:end_offset]
        split_tensors.append(split_tensor.reshape(new_shape[:-2] + (-1,)))
        start_offset = end_offset

    return split_tensors


MODEL_MATMUL_FUSION_TRUTH_TABLE = {
    ("Qwen/Qwen2.5-7B-Instruct", 1024, 1, "QKVParallelLinear"): True,
    ("Qwen/Qwen2.5-7B-Instruct", 1024, 1, "MergedColumnParallelLinear"): False,
    ("Qwen/Qwen2.5-7B-Instruct", 2048, 1, "QKVParallelLinear"): False,
    ("Qwen/Qwen2.5-7B-Instruct", 2048, 1, "MergedColumnParallelLinear"): False,
    ("meta-llama/Llama-3.1-8B-Instruct", 1024, 1, "QKVParallelLinear"): False,
    ("meta-llama/Llama-3.1-8B-Instruct", 1024, 1, "MergedColumnParallelLinear"): False,
    ("meta-llama/Llama-3.1-8B-Instruct", 2048, 1, "QKVParallelLinear"): False,
    ("meta-llama/Llama-3.1-8B-Instruct", 2048, 1, "MergedColumnParallelLinear"): False,
    (
        "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
        1024,
        1,
        "QKVParallelLinear",
    ): False,
    (
        "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
        1024,
        1,
        "MergedColumnParallelLinear",
    ): False,
    (
        "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
        2048,
        1,
        "QKVParallelLinear",
    ): False,
    (
        "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
        2048,
        1,
        "MergedColumnParallelLinear",
    ): False,
}


def get_model_matmul_fusion_assignment(
    model_name: str, batch_size: int, tp_size: int, layer_name: str
):
    key = (model_name, batch_size, tp_size, layer_name)
    return MODEL_MATMUL_FUSION_TRUTH_TABLE.get(key, True)
