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
from collections.abc import Callable
from threading import Lock

import jax
import jax.numpy as jnp
import torch
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.kernels.quantized_matmul.util import (
    fp8_dot,
    fp8_dot_quantized_matmul,
    fp8_dot_uses_pallas,
    quantize_tensor,
    xla_quantized_matmul,
)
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
        m_orig = x.shape[0]
        m_pad = 64 if m_orig == 48 else ((m_orig + 7) & ~7)
        if m_orig != m_pad:
            x = jnp.pad(x, ((0, m_pad - m_orig), (0, 0)))
        out = gmm_v2(
            lhs=x,
            rhs=w_q[None],  # [n_in, n_out] -> [1, n_in, n_out]
            group_sizes=jnp.array([x.shape[0]], dtype=jnp.int32),
            rhs_scale=w_s,
            group_offset=jnp.array([0], dtype=jnp.int32),
            preferred_element_type=x.dtype,
            maybe_quantize_lhs=True,
            zero_initialize=True,
        )
        return out[:m_orig] if m_orig != m_pad else out
    # Rows is static at trace time, so each token bucket picks one path.
    # W8A16 is only measured with FP8 weights; int8 weights keep W8A8.
    rows = x.shape[0]
    use_w8a16 = 0 < rows <= w8a16_max_rows and jnp.issubdtype(w_q.dtype, jnp.floating)
    if use_w8a16:
        # Logged at trace time, so absent when executables load from the
        # compile cache.
        logger.info_once(
            "FP8 dense linears use W8A16 (bf16 activations) for the %d-row "
            "token bucket (TPU_FP8_LINEAR_W8A16_MAX_ROWS=%d).",
            rows,
            w8a16_max_rows,
        )
    m_orig = rows
    if m_orig % 8 != 0:
        x = jnp.pad(x, ((0, ((m_orig + 7) & ~7) - m_orig), (0, 0)))
    if not use_w8a16 and fp8_dot_uses_pallas(
        jax.ShapeDtypeStruct(x.shape, w_q.dtype), w_q
    ):
        # TPU generations before 7, FP8 x FP8: the same arithmetic with the
        # contraction in a Pallas kernel, single-block or tiled over output
        # columns past 64 MiB (kernels/quantized_matmul/util).
        out = fp8_dot_quantized_matmul(x, w_q, w_s)
    else:
        out = xla_quantized_matmul(x, w_q, w_s, quantize_activation=not use_w8a16)
    return out[:m_orig] if m_orig % 8 != 0 else out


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


def _prequant_matmul_jax(
    x_q: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_s: jax.Array
) -> jax.Array:
    """FP8 dense matmul consuming pre-quantized `(x_q, x_scale)` on (k, n) weights."""
    m_orig = x_q.shape[0]
    if m_orig % 8 != 0:
        pad_rows = ((m_orig + 7) & ~7) - m_orig
        x_q = jnp.pad(x_q, ((0, pad_rows), (0, 0)))
        x_scale = jnp.pad(x_scale, ((0, pad_rows), (0, 0)))
    # The XLA dot_general, except on TPU generations before 7 where it is a
    # Pallas kernel returning the same f32 accumulator; see fp8_dot.
    out = fp8_dot(x_q, w_q).astype(jnp.float32)
    out *= x_scale
    out *= jnp.expand_dims(w_s, 0)
    out = out.astype(jnp.bfloat16)
    return out[:m_orig] if m_orig % 8 != 0 else out


_quantized_matmul_prequant_op: Callable | None = None
_quantized_matmul_prequant_op_lock = Lock()


def _init_quantized_matmul_prequant_op() -> Callable:
    global _quantized_matmul_prequant_op
    with _quantized_matmul_prequant_op_lock:
        if _quantized_matmul_prequant_op is not None:
            return _quantized_matmul_prequant_op

        op = pallas.jax_op(
            "pallas::quantized_matmul_prequant_kernel", _prequant_matmul_jax
        )

        def _fake_quantized_matmul_prequant(
            x_q: torch.Tensor,
            x_scale: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
        ):
            del x_scale, w_s
            return torch.empty(
                x_q.shape[0], w_q.shape[-1], dtype=torch.bfloat16, device=x_q.device
            )

        op.register_fake(_fake_quantized_matmul_prequant)
        _quantized_matmul_prequant_op = op
        return op


def _get_quantized_matmul_prequant_op() -> Callable:
    if _quantized_matmul_prequant_op is not None:
        return _quantized_matmul_prequant_op
    return _init_quantized_matmul_prequant_op()


def quantized_matmul_prequant(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
) -> torch.Tensor:
    """Torch entry point for FP8 per-channel matmul with pre-quantized activations."""
    if x_q.shape[-1] != w_q.shape[0]:
        raise ValueError(
            f"Input hidden dim {x_q.shape[-1]} must match weight hidden dim "
            f"{w_q.shape[0]}."
        )
    orig_out_shape = (*x_q.shape[:-1], w_q.shape[-1])
    x_q_2d = x_q.reshape(-1, x_q.shape[-1])
    x_scale_2d = x_scale.reshape(-1, 1)
    out_2d = _get_quantized_matmul_prequant_op()(x_q_2d, x_scale_2d, w_q, w_s)
    return out_2d.reshape(orig_out_shape)


def _exact_bf16(x: jax.Array) -> jax.Array:
    """Preserve exact BF16 intermediate rounding inside a single XLA fusion."""
    return jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16),
        jnp.bfloat16,
    )


def _apply_mlp_act_exact(
    gu: jax.Array, swiglu_limit: float | None = None
) -> jax.Array:
    """Bit-exact JAX match for PyTorch SiluAndMul / SiluAndMulWithClamp."""
    half = gu.shape[-1] // 2
    gate = gu[..., :half]
    up = gu[..., half:]
    if swiglu_limit is not None:
        gate = _exact_bf16(jnp.clip(gate, max=swiglu_limit))
        up = _exact_bf16(jnp.clip(up, min=-swiglu_limit, max=swiglu_limit))
    silu_gate = _exact_bf16(
        gate.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
    )
    return _exact_bf16(silu_gate * up)


def _fused_swiglu_fp8_quant_xla(
    gu: jax.Array, swiglu_limit: float | None = None
) -> tuple[jax.Array, jax.Array]:
    """Fuse SwiGLU + dynamic row-wise FP8 quantization directly in VMEM S(1)."""
    return quantize_tensor(
        _apply_mlp_act_exact(gu, swiglu_limit), jnp.float8_e4m3fn
    )


def _quantized_mlp_jax(
    x: jax.Array,
    w_gu: jax.Array,
    s_gu: jax.Array,
    w_dn: jax.Array,
    s_dn: jax.Array,
    *,
    swiglu_limit: float | None = None,
) -> jax.Array:
    """Fused bit-exact gate_up + SiluAndMul[WithClamp] + down quantized matmul."""
    gu = _exact_bf16(_quantized_matmul_jax(x, w_gu, s_gu))
    if len(s_dn.shape) == 1 and w_dn.dtype == jnp.float8_e4m3fn:
        act_q, act_scale = _fused_swiglu_fp8_quant_xla(gu, swiglu_limit)
        return _prequant_matmul_jax(act_q, act_scale, w_dn, s_dn)
    act = _apply_mlp_act_exact(gu, swiglu_limit)
    return _quantized_matmul_jax(act, w_dn, s_dn)


def _quantized_mlp_prequant_jax(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_gu: jax.Array,
    s_gu: jax.Array,
    w_dn: jax.Array,
    s_dn: jax.Array,
    *,
    swiglu_limit: float | None = None,
) -> jax.Array:
    """Fused bit-exact prequant gate_up + SiluAndMul[WithClamp] + down matmul."""
    gu = _exact_bf16(_prequant_matmul_jax(x_q, x_scale, w_gu, s_gu))
    if len(s_dn.shape) == 1 and w_dn.dtype == jnp.float8_e4m3fn:
        act_q, act_scale = _fused_swiglu_fp8_quant_xla(gu, swiglu_limit)
        return _prequant_matmul_jax(act_q, act_scale, w_dn, s_dn)
    act = _apply_mlp_act_exact(gu, swiglu_limit)
    return _quantized_matmul_jax(act, w_dn, s_dn)


_quantized_mlp_ops: dict[float | None, Callable] = {}
_quantized_mlp_ops_lock = Lock()
_quantized_mlp_prequant_ops: dict[float | None, Callable] = {}
_quantized_mlp_prequant_ops_lock = Lock()


def _format_limit_tag(swiglu_limit: float | None) -> str:
    if swiglu_limit is None:
        return "none"
    return str(swiglu_limit).replace(".", "p").replace("-", "m")


def _init_quantized_mlp_op(swiglu_limit: float | None) -> Callable:
    with _quantized_mlp_ops_lock:
        op = _quantized_mlp_ops.get(swiglu_limit)
        if op is not None:
            return op

        def _impl(
            x: jax.Array,
            w_gu: jax.Array,
            s_gu: jax.Array,
            w_dn: jax.Array,
            s_dn: jax.Array,
        ) -> jax.Array:
            return _quantized_mlp_jax(
                x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=swiglu_limit
            )

        tag = _format_limit_tag(swiglu_limit)
        op = pallas.jax_op(f"pallas::quantized_mlp_kernel_{tag}", _impl)

        def _fake_quantized_mlp(
            x: torch.Tensor,
            w_gu: torch.Tensor,
            s_gu: torch.Tensor,
            w_dn: torch.Tensor,
            s_dn: torch.Tensor,
        ):
            del w_gu, s_gu, s_dn
            return torch.empty(
                x.shape[0], w_dn.shape[-1], dtype=x.dtype, device=x.device
            )

        op.register_fake(_fake_quantized_mlp)
        _quantized_mlp_ops[swiglu_limit] = op
        return op


def _get_quantized_mlp_op(swiglu_limit: float | None = None) -> Callable:
    op = _quantized_mlp_ops.get(swiglu_limit)
    if op is not None:
        return op
    return _init_quantized_mlp_op(swiglu_limit)


def _init_quantized_mlp_prequant_op(swiglu_limit: float | None) -> Callable:
    with _quantized_mlp_prequant_ops_lock:
        op = _quantized_mlp_prequant_ops.get(swiglu_limit)
        if op is not None:
            return op

        def _impl(
            x_q: jax.Array,
            x_scale: jax.Array,
            w_gu: jax.Array,
            s_gu: jax.Array,
            w_dn: jax.Array,
            s_dn: jax.Array,
        ) -> jax.Array:
            return _quantized_mlp_prequant_jax(
                x_q,
                x_scale,
                w_gu,
                s_gu,
                w_dn,
                s_dn,
                swiglu_limit=swiglu_limit,
            )

        tag = _format_limit_tag(swiglu_limit)
        op = pallas.jax_op(f"pallas::quantized_mlp_prequant_kernel_{tag}", _impl)

        def _fake_quantized_mlp_prequant(
            x_q: torch.Tensor,
            x_scale: torch.Tensor,
            w_gu: torch.Tensor,
            s_gu: torch.Tensor,
            w_dn: torch.Tensor,
            s_dn: torch.Tensor,
        ):
            del x_scale, w_gu, s_gu, s_dn
            return torch.empty(
                x_q.shape[0],
                w_dn.shape[-1],
                dtype=torch.bfloat16,
                device=x_q.device,
            )

        op.register_fake(_fake_quantized_mlp_prequant)
        _quantized_mlp_prequant_ops[swiglu_limit] = op
        return op


_init_quantized_matmul_prequant_op()
for _default_lim in (None, 7.0, 20.0):
    _init_quantized_mlp_op(_default_lim)
    _init_quantized_mlp_prequant_op(_default_lim)


def _get_quantized_mlp_prequant_op(swiglu_limit: float | None = None) -> Callable:
    op = _quantized_mlp_prequant_ops.get(swiglu_limit)
    if op is not None:
        return op
    return _init_quantized_mlp_prequant_op(swiglu_limit)


def quantized_mlp(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    s_gu: torch.Tensor,
    w_dn: torch.Tensor,
    s_dn: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Torch entry point for fused gate_up + SiluAndMul[WithClamp] + down."""
    orig_out_shape = (*x.shape[:-1], w_dn.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = _get_quantized_mlp_op(swiglu_limit)(x_2d, w_gu, s_gu, w_dn, s_dn)
    return out_2d.reshape(orig_out_shape)


def quantized_mlp_prequant(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_gu: torch.Tensor,
    s_gu: torch.Tensor,
    w_dn: torch.Tensor,
    s_dn: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Torch entry point for fused prequant gate_up + SiluAndMul[WithClamp] + down."""
    orig_out_shape = (*x_q.shape[:-1], w_dn.shape[-1])
    x_q_2d = x_q.reshape(-1, x_q.shape[-1])
    x_scale_2d = x_scale.reshape(-1, 1)
    out_2d = _get_quantized_mlp_prequant_op(swiglu_limit)(
        x_q_2d, x_scale_2d, w_gu, s_gu, w_dn, s_dn
    )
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

_get_quantized_matmul_op()
_init_quantized_matmul_prequant_op()
for _preload_lim in (None, 7.0, 20.0):
    _init_quantized_mlp_op(_preload_lim)
    _init_quantized_mlp_prequant_op(_preload_lim)
