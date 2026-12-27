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
from torch.tpu import pallas
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
)

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    LHS_QUANT_BLOCK_SIZE,
    PACKED_LHS_SCALE_COLS,
    gmm_v2,
    packed_lhs_supported,
)
from vllm_torchtpu.kernels.megablox.quantize_lhs import quantize_lhs_packed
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


def _get_x_q_dtype(w_q_dtype: jnp.dtype) -> jax.typing.DTypeLike:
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
    return xla_quantized_matmul(x, w_q, w_s, quantize_activation=not use_w8a16)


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


# A bf16 activation the blockwise path's gmm_v2 would quantize, quantized and
# packed ahead (`quantize_lhs_packed`): data is int8 [m, k + PACKED_LHS_SCALE_COLS],
# each row's FP8 values then its block scales' bytes. One collective moves such
# rows, and gmm_v2 reads them in place. Unlike vLLM's QuantizedActivation
# contract, scale is the data tensor itself (the scales ride in its rows), and
# producers read TAKES_PACKED_BLOCK_FP8_ATTR instead of `get_input_quant_key`:
# the producer is TPU code (dense_sequence_parallel) and so are the consumers.
PACKED_BLOCK_FP8 = QuantKey(
    torch.float8_e4m3fn,
    ScaleDesc(torch.bfloat16, False, GroupShape(1, LHS_QUANT_BLOCK_SIZE)),
)


# Set on a linear at weight load (`mark_packed_block_fp8`): `quantized_matmul`
# takes a PACKED_BLOCK_FP8 activation for its weight. Read under torch.compile,
# which must not run the tiling check itself.
TAKES_PACKED_BLOCK_FP8_ATTR = "_tpu_takes_packed_block_fp8"


def _packed_block_fp8_weight(w_q: torch.Tensor, w_s: torch.Tensor | None) -> bool:
    """An FP8 canonical (k, n) weight whose scale blocks are gmm_v2's lhs
    blocks, so the packed rows are the ones gmm_v2 would quantize."""
    if w_s is None or w_q.dtype != torch.float8_e4m3fn or w_q.ndim != 2:
        return False
    k, n = w_q.shape
    return w_s.dtype == torch.float32 and tuple(w_s.shape) == (
        1,
        k // LHS_QUANT_BLOCK_SIZE,
        1,
        n,
    )


def mark_packed_block_fp8(layer: torch.nn.Module) -> None:
    """Records on `layer`, after its runtime weight is final, whether
    `quantized_matmul` takes PACKED_BLOCK_FP8 for it: a blockwise FP8 weight
    and a gmm_v2 that reads packed rows against it (`packed_lhs_supported`).
    Off a TPU (CPU unit tests) there is no chip to ask, and nothing packs."""
    w_q, w_s = layer.weight, getattr(layer, "weight_scale", None)
    takes = (
        w_q.device.type == "tpu"
        and _packed_block_fp8_weight(w_q, w_s)
        and packed_lhs_supported(*w_q.shape)
    )
    if takes:
        _register_packed_block_fp8_ops()
    setattr(layer, TAKES_PACKED_BLOCK_FP8_ATTR, takes)


def _packed_block_fp8_matmul_jax(
    x_packed: jax.Array, w_q: jax.Array, w_s: jax.Array
) -> jax.Array:
    """`_quantized_matmul_jax`'s blockwise gmm_v2 call on packed rows."""
    return gmm_v2(
        lhs=x_packed,
        rhs=w_q[None],
        group_sizes=jnp.array([x_packed.shape[0]], dtype=jnp.int32),
        rhs_scale=w_s,
        group_offset=jnp.array([0], dtype=jnp.int32),
        preferred_element_type=jnp.bfloat16,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        lhs_packed_dtype=jnp.bfloat16,
    )


def _quantize_lhs_packed_jax(x: jax.Array) -> jax.Array:
    return quantize_lhs_packed(x)


# The packed-rows ops, built at weight load (`mark_packed_block_fp8`): their
# construction takes a lock, which torch.compile cannot trace.
_packed_ops: dict[str, Callable] = {}
_packed_ops_lock = Lock()


def _fake_quantize_lhs_packed(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], x.shape[1] + PACKED_LHS_SCALE_COLS), dtype=torch.int8
    )


def _fake_packed_block_fp8_matmul(
    x_packed: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor
) -> torch.Tensor:
    del w_s
    return x_packed.new_empty((x_packed.shape[0], w_q.shape[-1]), dtype=torch.bfloat16)


def _register_packed_block_fp8_ops() -> None:
    with _packed_ops_lock:
        if _packed_ops:
            return
        quantize = pallas.jax_op(
            "pallas::quantize_lhs_packed", _quantize_lhs_packed_jax
        )
        quantize.register_fake(_fake_quantize_lhs_packed)
        matmul = pallas.jax_op(
            "pallas::packed_block_fp8_matmul", _packed_block_fp8_matmul_jax
        )
        matmul.register_fake(_fake_packed_block_fp8_matmul)
        _packed_ops.update(quantize=quantize, matmul=matmul)


def pack_block_fp8(x: torch.Tensor) -> torch.Tensor:
    """bf16 `[m, k]` -> the int8 rows of a PACKED_BLOCK_FP8 activation."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(
            f"pack_block_fp8 expects 2-D bfloat16 rows, got {x.dtype} {tuple(x.shape)}"
        )
    return _packed_ops["quantize"](x)


def packed_block_fp8_activation(
    rows: torch.Tensor, num_tokens: int | torch.SymInt
) -> QuantizedActivation:
    """`pack_block_fp8`'s rows (all tokens' rows, e.g. after an all-gather)
    as the activation a blockwise FP8 linear takes."""
    k = rows.shape[1] - PACKED_LHS_SCALE_COLS
    return QuantizedActivation(
        data=rows,
        scale=rows,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=PACKED_BLOCK_FP8,
    )


def packed_block_fp8_rows(x: QuantizedActivation, k: int) -> torch.Tensor:
    """The int8 rows of a PACKED_BLOCK_FP8 activation for a k-input linear."""
    packed = as_quantized_activation(x, PACKED_BLOCK_FP8)
    assert packed is not None
    if packed.data.ndim != 2 or packed.data.shape[1] != k + PACKED_LHS_SCALE_COLS:
        raise ValueError(
            f"Packed rows {tuple(packed.data.shape)} do not hold a {k}-wide input"
        )
    return packed.data


def quantized_matmul(
    x: torch.Tensor | QuantizedActivation,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    """Torch entry point for the runtime FP8 dense-linear matmul.

    Reshapes `x` to 2-D, dispatches through a cached `pallas.jax_op`, and
    reshapes the output back. `w_q` is the canonical (k, n) layout
    `[n_in, n_out]`. The underlying JAX function picks `gmm_v2` when `w_s` is
    rank-4 `[1, n_in_blocks, 1, n_out]`, and the per-channel dot_general path
    when `w_s` is 1-D `[n_out]`. A PACKED_BLOCK_FP8 `x` (for a weight
    `mark_packed_block_fp8` admits) goes to the same gmm_v2 call on its rows.
    """
    if isinstance(x, QuantizedActivation):
        if not _packed_block_fp8_weight(w_q, w_s):
            raise ValueError(
                f"A packed FP8 activation needs a blockwise FP8 weight; got "
                f"{w_q.dtype}{list(w_q.shape)} with scale {list(w_s.shape)}"
            )
        rows = packed_block_fp8_rows(x, w_q.shape[0])
        return _packed_ops["matmul"](rows, w_q, w_s)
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
