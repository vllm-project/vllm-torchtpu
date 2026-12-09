from collections.abc import Callable
from threading import Lock
from typing import cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental import xla_metadata
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny
from vllm_torchtpu.kernels.quantized_matmul.util import (
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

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

# TPU_DCP_MLA_OPROJ_ALL_REDUCE: set on a row-parallel FP8 linear whose rows the
# FP8 loader also gathers over the DCP group (`weight_dcp`, `weight_scale_dcp`).
DCP_ROWS_ATTR = "_tpu_dcp_rows"

# TPU_FP8_LINEAR_PALLAS: set on a linear layer whose decode rows go to the
# weight-streaming kernel; the value is the layer's output width. A layer whose
# width is not a lane multiple also carries a zero-padded K-major copy of its
# weight for the kernel, as these two parameters (the M > 16 XLA path keeps the
# original weight: it is fast only on that layout).
FP8_PALLAS_N_ATTR = "_tpu_fp8_pallas_n_out"
FP8_PALLAS_WEIGHT = "weight_pallas"
FP8_PALLAS_SCALE = "weight_scale_pallas"
# TPU_IDX_TOPK_SCHED_GROUPS: the kernel's XLA scheduling group, on a DCP indexer
# layer's q_b_proj (G2: it runs under the cross-rank SparseCore top-k).
FP8_PALLAS_SCHED_GROUP_ATTR = "_tpu_fp8_pallas_sched_group"
# TPU_FP8_SKINNY_HBM_PIN_SITES: set (True) on a layer whose kernel weight operand is
# constrained to HBM, so XLA cannot stage it into VMEM ahead of the call.
FP8_PALLAS_HBM_PIN_ATTR = "_tpu_fp8_pallas_hbm_pin"
# TPU_FUSED_ADD_RMSNORM_QUANT: a per-channel FP8 linear paired with the
# residual-stream norm in front of it holds a PrequantSlot under this attribute;
# the norm holds the same slot. The norm's forward puts
# `(x_q [m, k], x_scale f32 [m, 1])` in it and `apply` takes and clears it.
PREQUANT_ATTR = "_tpu_prequant_slot"
# Set on a per-channel FP8 linear whose (k, n) weight and scale were re-stored
# zero-padded to a lane multiple (`pad_fp8_weight_to_lanes`); the value is the
# real output width, which `apply` slices its output back to.
FP8_OUT_COLS_ATTR = "_tpu_fp8_out_cols"


def lane_padded_fp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A flipped `[n_in, n_out]` fp8 weight and its per-channel scale with
    `n_out` zero-padded to a lane multiple (unit scale on the pad), moving raw
    bytes so no fp8-specific pad support is needed on the device. XLA stores
    the padded weight row-major (K-major); at an `n_out` that is not a lane
    multiple it stores the weight N-major (layout {0,1})."""
    n_in, n_out = weight.shape
    n_pad = fp8_skinny.padded_n(n_out)
    raw = torch.zeros(n_in, n_pad, dtype=torch.uint8, device=weight.device)
    raw[:, :n_out].copy_(weight.contiguous().view(torch.uint8))
    pad_scale = torch.ones(n_pad, dtype=scale.dtype, device=scale.device)
    pad_scale[:n_out].copy_(scale)
    return raw.view(weight.dtype), pad_scale


def pad_fp8_weight_to_lanes(layer: torch.nn.Module) -> None:
    """Re-store a per-channel FP8 linear's weight and scale lane-padded
    (`lane_padded_fp8`), in place of the originals: for a consumer that wants
    the weight K-major. `apply` keeps returning the real width. Assumes no
    in-place weight reload after it (a reload expects the checkpoint shape)."""
    from vllm.model_executor.utils import replace_parameter

    from vllm_torchtpu.utils import fresh_buffer

    weight = cast(torch.Tensor, layer.weight).data
    w_pad, s_pad = lane_padded_fp8(weight, cast(torch.Tensor, layer.weight_scale).data)
    # The padded weight is a dtype view of a uint8 buffer: as a parameter it
    # would be re-materialized by a `tt_jit_as_strided` program every step.
    w_pad, s_pad = fresh_buffer(w_pad), fresh_buffer(s_pad)
    replace_parameter(layer, "weight", torch.nn.Parameter(w_pad, requires_grad=False))
    replace_parameter(
        layer, "weight_scale", torch.nn.Parameter(s_pad, requires_grad=False)
    )
    setattr(layer, FP8_OUT_COLS_ATTR, weight.shape[1])


def is_xla_fp8_projection(layer: torch.nn.Module) -> bool:
    """Whether a prefill-sized `layer(x)` is ``xla_quantized_matmul(x, weight,
    weight_scale)``: a per-channel fp8 weight in (k, n) layout, no bias, no
    gathered output, no padded kernel copy or padded weight. Every fused path
    that runs such a projection itself asks this one predicate."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    weight = getattr(layer, "weight", None)
    scale = getattr(layer, "weight_scale", None)
    return (
        isinstance(getattr(layer, "quant_method", None), VllmFp8LinearMethodTPU)
        and weight is not None
        and weight.dtype == torch.float8_e4m3fn
        and weight.dim() == 2
        and scale is not None
        and scale.dim() == 1
        and getattr(layer, "bias", None) is None
        and not getattr(layer, "gather_output", False)
        and not getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
        and getattr(layer, FP8_PALLAS_WEIGHT, None) is None
        and getattr(layer, FP8_OUT_COLS_ATTR, None) is None
    )


class PrequantSlot:
    """A plain object shared by a norm and its linear, so the norm never holds
    the linear module: Dynamo would otherwise reach the linear's weights
    through the norm on one side of the token-count branch, and the two traces
    would lift the same buffers under different names (no bucket handover)."""

    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value = None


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


def _quantized_matmul_jax(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> jax.Array:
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
    return xla_quantized_matmul(x, w_q, w_s)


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
            x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
        ):
            del w_s
            return torch.empty(
                x.shape[0], w_q.shape[-1], dtype=x.dtype, device=x.device
            )

        op.register_fake(_fake_quantized_matmul)
        _quantized_matmul_kernel_op = op
        return op


def quantized_matmul(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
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
    out_2d = _get_quantized_matmul_op()(x_2d, w_q, w_s)
    return out_2d.reshape(orig_out_shape)


_prequantized_matmul_op: Callable | None = None


def _prequantized_matmul_jax(
    x_q: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_s: jax.Array
) -> jax.Array:
    return xla_prequantized_matmul(x_q, x_scale, w_q, w_s, jnp.bfloat16)


def get_prequantized_matmul_op() -> Callable:
    """TPU_FUSED_ADD_RMSNORM_QUANT consumer op (build outside Dynamo)."""
    global _prequantized_matmul_op
    if _prequantized_matmul_op is not None:
        return _prequantized_matmul_op
    with _quantized_matmul_kernel_op_lock:
        if _prequantized_matmul_op is not None:
            return _prequantized_matmul_op
        op = pallas.jax_op("pallas::prequantized_matmul", _prequantized_matmul_jax)

        def _fake(x_q, x_scale, w_q, w_s):
            del x_scale, w_s
            return torch.empty(
                x_q.shape[0], w_q.shape[1], dtype=torch.bfloat16, device=x_q.device
            )

        op.register_fake(_fake)
        _prequantized_matmul_op = op
        return op


def prequantized_matmul(
    x_q: torch.Tensor, x_scale: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
) -> torch.Tensor:
    """Per-channel FP8 linear on an activation quantized upstream:
    bit for bit ``quantized_matmul(x, w_q, w_s)`` when ``(x_q, x_scale)`` is
    ``quantize_tensor(x)`` (bf16 out). ``w_q`` is (k, n), ``w_s`` [n].

    Runs inside the compiled forward, so it only reads the op that
    ``get_prequantized_matmul_op`` built at arming (rmsnorm.arm_prequant):
    Dynamo cannot trace the lock or the lazy construction."""
    op = _prequantized_matmul_op
    if op is None:
        raise RuntimeError(
            "prequantized_matmul op not built: call get_prequantized_matmul_op() "
            "at load (rmsnorm.arm_prequant does)"
        )
    return op(x_q, x_scale, w_q, w_s)


def _fp8_linear_pallas_jax(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w_k: jax.Array | None = None,
    s_k: jax.Array | None = None,
    *,
    hbm_pin: bool = False,
) -> jax.Array:
    """`TPU_FP8_LINEAR_PALLAS` path: skinny (decode) rows go to the weight-streaming
    Pallas kernel, every other shape to `xla_quantized_matmul` on `(w_q, w_s)`.

    `(w_k, s_k)`, when given, is the kernel's zero-padded `[n_in, n_pad]` copy of a
    weight whose width is not a lane multiple; the kernel output is cut back to it.
    `hbm_pin`: constrain the kernel's weight operand to HBM (fp8_skinny `hbm_pin`).
    """
    return _fp8_linear_pallas(x, w_q, w_s, w_k, s_k, hbm_pin=hbm_pin)


def _fp8_linear_pallas_hbm_pinned_jax(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w_k: jax.Array | None = None,
    s_k: jax.Array | None = None,
) -> jax.Array:
    """`_fp8_linear_pallas_jax` with the kernel's weight constrained to HBM
    (TPU_FP8_SKINNY_HBM_PIN_SITES)."""
    return _fp8_linear_pallas(x, w_q, w_s, w_k, s_k, hbm_pin=True)


def _fp8_linear_pallas(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w_k: jax.Array | None,
    s_k: jax.Array | None,
    scheduling_group_id: int | None = None,
    hbm_pin: bool = False,
) -> jax.Array:
    n_out = w_q.shape[1]
    if w_k is None:
        kw, ks = w_q, w_s
    else:
        assert s_k is not None, "the padded weight w_k comes with its scale s_k"
        kw, ks = w_k, s_k
    if fp8_skinny.supports(x.shape[0], kw, ks):
        out = fp8_skinny.fp8_skinny_matmul(
            x,
            kw,
            ks,
            n_logical=n_out,
            scale_dma=envs.TPU_FP8_SKINNY_SCALE_DMA
            and fp8_skinny.scale_dma_applies(*kw.shape),
            hbm_pin=hbm_pin,
        )
        if scheduling_group_id is not None:
            # Tags the op that produced `out`: the kernel itself only when no
            # cut back to `n_out` follows it, i.e. without a padded copy.
            if w_k is not None:
                raise ValueError("a scheduling group needs an unpadded weight")
            out = cast(
                jax.Array,
                xla_metadata.set_xla_metadata(
                    out, _scheduling_group_id=scheduling_group_id
                ),
            )
        return out
    return xla_quantized_matmul(x, w_q, w_s)


def _fp8_linear_pallas_grouped_jax(
    scheduling_group_id: int, hbm_pin: bool = False
) -> Callable:
    """`_fp8_linear_pallas_jax` with the kernel in XLA scheduling group
    `scheduling_group_id` (`TPU_IDX_TOPK_SCHED_GROUPS`). The id is baked into
    the body rather than passed, so each id is its own op and lowering."""

    def _fp8_linear_pallas_grouped(
        x: jax.Array,
        w_q: jax.Array,
        w_s: jax.Array,
        w_k: jax.Array | None = None,
        s_k: jax.Array | None = None,
    ) -> jax.Array:
        return _fp8_linear_pallas(
            x, w_q, w_s, w_k, s_k, scheduling_group_id, hbm_pin=hbm_pin
        )

    return _fp8_linear_pallas_grouped


_fp8_linear_pallas_ops: dict[tuple[bool, int | None, bool], Callable] = {}


def get_fp8_linear_pallas_op(
    padded_copy: bool, scheduling_group_id: int | None = None, hbm_pin: bool = False
) -> Callable:
    """The cached torch op; build it outside Dynamo (load time), it takes a Lock.

    A `scheduling_group_id` gets its own op (`TPU_IDX_TOPK_SCHED_GROUPS`), and so
    does `hbm_pin` (TPU_FP8_SKINNY_HBM_PIN_SITES)."""
    key = (padded_copy, scheduling_group_id, hbm_pin)
    op = _fp8_linear_pallas_ops.get(key)
    if op is not None:
        return op
    with _quantized_matmul_kernel_op_lock:
        op = _fp8_linear_pallas_ops.get(key)
        if op is not None:
            return op
        name = "pallas::fp8_linear_pallas" + ("_padded" if padded_copy else "")
        fn = _fp8_linear_pallas_hbm_pinned_jax if hbm_pin else _fp8_linear_pallas_jax
        if scheduling_group_id is not None:
            name += f"_g{scheduling_group_id}"
            fn = _fp8_linear_pallas_grouped_jax(scheduling_group_id, hbm_pin)
        if hbm_pin:
            name += "_hbm"
        op = pallas.jax_op(name, fn)

        def _fake(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, *rest):
            del w_s, rest
            return torch.empty(x.shape[0], w_q.shape[1], dtype=x.dtype, device=x.device)

        op.register_fake(_fake)
        _fp8_linear_pallas_ops[key] = op
        return op


def quantized_matmul_pallas(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_kernel: torch.Tensor | None = None,
    s_kernel: torch.Tensor | None = None,
    scheduling_group_id: int | None = None,
    hbm_pin: bool = False,
) -> torch.Tensor:
    """Torch entry point for `TPU_FP8_LINEAR_PALLAS` (per-channel FP8, (k, n) weight).
    Same contract as `quantized_matmul`; `(w_kernel, s_kernel)` is the optional padded
    kernel copy, `scheduling_group_id` the kernel's XLA scheduling group, `hbm_pin`
    constrains the kernel's weight operand to HBM."""
    if x.shape[-1] != w_q.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[-1]} must match weight hidden dim "
            f"{w_q.shape[0]}."
        )
    x_2d = x.reshape(-1, x.shape[-1])
    if w_kernel is None:
        out_2d = get_fp8_linear_pallas_op(False, scheduling_group_id, hbm_pin)(
            x_2d, w_q, w_s
        )
    else:
        out_2d = get_fp8_linear_pallas_op(True, scheduling_group_id, hbm_pin)(
            x_2d, w_q, w_s, w_kernel, s_kernel
        )
    return out_2d.reshape(*x.shape[:-1], w_q.shape[1])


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
