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

import dataclasses
import functools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Util.


def swigluoai(
    gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0
) -> jax.Array:
    """Activation used in some models such as GPT-OSS."""

    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    glu = gate * jax.nn.sigmoid(alpha * gate)
    return (up + 1.0) * glu


def silu_and_mul_with_clamp(
    gate: jax.Array, up: jax.Array, limit: float = 10.0
) -> jax.Array:
    """Activation used in some models DeepSeek V4."""
    # The limit value is from DSV4's config.
    # TODO: pass limit from model config, instead of hardcoding here.
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    return jax.nn.silu(gate) * up


def silu_and_mul_bf16(gate: jax.Array, up: jax.Array) -> jax.Array:
    """SiLU-and-mul with the bfloat16 roundings of upstream vLLM's SiluAndMul.

    Unfused, the w13 GEMM writes gate and up as bfloat16 and SiluAndMul
    evaluates silu in float32 and rounds it to bfloat16 before the multiply.
    This reproduces those three roundings on float32 inputs (such as gmm_v2's
    accumulator) and returns bfloat16. The dtype is fixed to bfloat16 because
    the TPU platform runs MoE activations in bfloat16.
    """
    gate = gate.astype(jnp.bfloat16)
    up = up.astype(jnp.bfloat16)
    silu = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    return silu * up


def situ_and_mul(
    gate: jax.Array, up: jax.Array, beta: float, linear_beta: float | None
) -> jax.Array:
    gate = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * jnp.tanh(up / linear_beta)
    return gate * up


def interleave_lane(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """Interleaves two arrays along lane dim at zero-cost."""
    assert lhs.shape == rhs.shape
    chunk_size = pltpu.get_tpu_info().num_lanes
    num_chunks = lhs.shape[-1] // chunk_size
    lhs_chunks = jnp.split(lhs, num_chunks, axis=-1)
    rhs_chunks = jnp.split(rhs, num_chunks, axis=-1)
    interleaved = []
    for i in range(num_chunks):
        interleaved += [lhs_chunks[i], rhs_chunks[i]]
    return jnp.concat(interleaved, axis=-1)


def deinterleave_lane(val: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Deinterleaves an array along lane dim at zero-cost."""
    chunk_size = pltpu.get_tpu_info().num_lanes
    num_chunks = val.shape[-1] // chunk_size
    chunks = jnp.split(val, num_chunks, axis=-1)
    lhs = jnp.concat(chunks[0::2], axis=-1)
    rhs = jnp.concat(chunks[1::2], axis=-1)
    return lhs, rhs


def apply_act_fn(acc: jax.Array, fuse_act: str | None):
    """Applies a fused activation function to the accumulator.

    This function is used when an activation function is fused with the matrix
    multiplication. The input accumulator `acc` is expected to contain
    concatenated results for both the 'gate' and 'up' projections.

    Args:
        acc: The accumulator array, with the last dimension being 2 * tile_n.
        fuse_act: The name of the activation function to apply.

    Returns:
        The result of applying the activation function.

    Raises:
        NotImplementedError: If an unsupported `fuse_act` is provided.
    """

    if fuse_act is None:
        return acc

    acc_gate, acc_up = deinterleave_lane(acc)
    match fuse_act:
        case "silu":
            return jax.nn.silu(acc_gate) * acc_up
        case "silu_bf16":
            return silu_and_mul_bf16(acc_gate, acc_up).astype(acc.dtype)
        case "gelu":
            return jax.nn.gelu(acc_gate) * acc_up
        case "gelu_tanh":
            return jax.nn.gelu(acc_gate, approximate=True) * acc_up
        case "swigluoai":
            return swigluoai(acc_gate, acc_up)
        case "silu_and_mul_with_clamp":
            return silu_and_mul_with_clamp(acc_gate, acc_up)
        case str() if fuse_act.startswith("swiglustep:"):
            limit = float(fuse_act.split(":")[1])
            # vLLM SwigluStepAndMul clamps after SiLU, unlike DeepSeek-V4.
            gate = jnp.minimum(jax.nn.silu(acc_gate), limit)
            return gate * jnp.clip(acc_up, -limit, limit)
        case str() if fuse_act.startswith("situ:"):
            _, beta, linear_beta = fuse_act.split(":")
            linear_beta = None if linear_beta == "none" else float(linear_beta)
            return situ_and_mul(acc_gate, acc_up, float(beta), linear_beta)
        case _:
            raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def align_to(x, a):
    return pl.cdiv(x, a) * a


def _get_lhs_sublane_size(dtype: jnp.dtype, size_m: int) -> int:
    """Sublane block size the kernel processes lhs rows in."""
    size_lhs_sublane = pltpu.get_tpu_info().get_sublane_tiling(dtype)
    size_lhs_sublane = min(size_lhs_sublane, size_m)
    return size_lhs_sublane


def compact_scale_tile_fits(tile_k: int, quant_block_size: int, size_k: int) -> bool:
    """Whether a K tile's compact uint8 scale rows form a valid block.

    Compact scales put a tile's quant blocks on the sublane axis of an 8-bit
    array, so the tile must hold a multiple of the uint8 sublane tiling, or all
    of K's blocks.
    """
    blocks = pl.cdiv(tile_k, quant_block_size)
    scale_rows = pltpu.get_tpu_info().get_sublane_tiling(jnp.uint8)
    return blocks % scale_rows == 0 or blocks * quant_block_size == size_k


def get_packing_factor(storage_dtype: jnp.dtype, quant_dtype: jnp.dtype | None) -> int:
    if quant_dtype is None or quant_dtype == storage_dtype:
        return 1
    storage_bits = jax.dtypes.itemsize_bits(storage_dtype)
    quant_bits = jax.dtypes.itemsize_bits(quant_dtype)
    packing_factor, remainder = divmod(storage_bits, quant_bits)
    if remainder != 0:
        raise ValueError(
            f"Storage dtype {storage_dtype} is not divisible by "
            f"quant dtype {quant_dtype}"
        )
    return packing_factor


# Define data classes.


class RhsRef(ABC):
    """Abstract class that defines interfaces for rhs values."""

    @abstractmethod
    def get_weight(self) -> jax.Array: ...

    @abstractmethod
    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        """Returns scale array, optionally replicated across sublanes."""
        ...

    @abstractmethod
    def get_bias(self) -> jax.Array: ...

    @abstractmethod
    def get_global_scale(self) -> jax.Array: ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef(RhsRef):
    """Dataclass for a single weights."""

    weight: Any
    scale: Any | None
    bias: Any | None
    global_scale: Any | None = None

    def get_weight(self) -> jax.Array:
        return self.weight[...]

    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        assert self.scale is not None
        if self.scale.dtype == jnp.float8_e4m3fn:
            # Compact E4M3 scales: convert the dense [blocks, tn] block first.
            scale = self.scale[...].astype(jnp.float32)[:, None, :]
            if replicate_size is not None:
                scale = jnp.broadcast_to(
                    scale, (scale.shape[0], replicate_size, scale.shape[-1])
                )
            return scale
        if replicate_size is not None:
            # Perform zero-stride load for efficient broadcasting across sublanes.
            return self.scale[:, pl.ds(0, replicate_size, 0), :]
        return self.scale[...]

    def get_bias(self) -> jax.Array:
        assert self.bias is not None
        return self.bias[...]

    def get_global_scale(self) -> jax.Array:
        assert self.global_scale is not None
        return self.global_scale[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedWeightsRef(RhsRef):
    """Dataclass for gate and up weights used in fused activation."""

    gate: WeightsRef
    up: WeightsRef

    def get_weight(self) -> jax.Array:
        w_gate = self.gate.get_weight()
        w_up = self.up.get_weight()
        return interleave_lane(w_gate, w_up)

    def get_scale(self, replicate_size: int | None = None) -> jax.Array:
        s_gate = self.gate.get_scale(replicate_size)
        s_up = self.up.get_scale(replicate_size)
        return interleave_lane(s_gate, s_up)

    def get_bias(self) -> jax.Array:
        b_gate = self.gate.get_bias()
        b_up = self.up.get_bias()
        return interleave_lane(b_gate, b_up)

    def get_global_scale(self) -> jax.Array:
        g_gate = self.gate.get_global_scale()
        g_up = self.up.get_global_scale()
        return interleave_lane(g_gate, g_up)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    gm_id_to_group_id: jax.Array
    gm_id_to_m_offset: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RoutingRefs:
    """Optional per-row routing/scale refs streamed alongside LHS."""

    lhs_scale: Any | None = None
    lhs_gather_ids: Any | None = None
    unpermute_tok_ids: Any | None = None
    unpermute_weights: Any | None = None


@dataclasses.dataclass(frozen=True)
class TileSizes:
    tile_m: int
    tile_k: int
    tile_n: int
    bucket_base: int


@dataclasses.dataclass(frozen=True)
class Dimensions:
    size_m: int
    size_k: int
    size_n: int
    size_group: int
    size_lhs_group: int
    size_lhs_sublane: int


@dataclasses.dataclass(frozen=True)
class InputConfigs:
    quant_dtype: jnp.dtype | None
    quant_block_size: int
    dtype: jnp.dtype
    has_bias: bool = False
    has_scale: bool = False
    has_global_scale: bool = False
    has_compact_scale: bool = False

    @property
    def should_unpack(self) -> bool:
        """True if rhs weights are sub-byte (e.g. INT4) packed in
        INT32/UINT32 carriers."""
        return get_packing_factor(self.dtype, self.quant_dtype) > 1

    @property
    def should_dequantize_before_matmul(self) -> bool:
        """Dequantize rhs before matmul if block size limits MXU utilization."""
        if not self.has_scale:
            return False
        assert self.quant_block_size is not None
        mxu_size = pltpu.get_tpu_info().mxu_column_size
        return self.quant_block_size < mxu_size

    @property
    def should_dequantize_after_matmul(self) -> bool:
        return self.has_scale and not self.should_dequantize_before_matmul

    @property
    def should_quantize(self) -> bool:
        if self.quant_dtype is None:
            return False
        return self.quant_dtype != self.dtype


@dataclasses.dataclass(frozen=True)
class GmmConfigs:
    tiles: TileSizes
    dims: Dimensions
    lhs_cfgs: InputConfigs
    rhs_cfgs: InputConfigs
    out_dtype: jnp.dtype
    acc_dtype: jnp.dtype
    zero_init: bool
    fuse_act: str | None
    has_lhs_gather: bool = False
    lhs_num_tokens: int = 0
    unpermute_num_tokens: int | None = None

    @property
    def num_quant_blocks_per_tile_k(self) -> int:
        return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)

    @property
    def out_size_n(self) -> int:
        if self.fuse_act is None:
            return self.dims.size_n
        else:
            return self.dims.size_n // 2

    @property
    def has_unpermute(self) -> bool:
        return self.unpermute_num_tokens is not None


TileFn = Callable[[Dimensions, InputConfigs, InputConfigs, int, str | None], TileSizes]


class IndexMaps:
    """Index maps for GMM kernel."""

    def __init__(self, metadata_ref: MetadataRef, cfgs: GmmConfigs):
        self.metadata_ref = metadata_ref
        self.cfgs = cfgs

    def lhs_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, k_id)

    def row_meta_index_map(self, _: jax.Array, gm_id: jax.Array, _k: jax.Array):
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, 0)

    def rhs_weight_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, k_id, n_id)

    def rhs_bias_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, 0, n_id)

    def rhs_scale_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        # Simply multiplying k_id by num_quant_blocks_per_tile_k will not work
        # since a single quant block could be shared along multiple k tile.
        k_row = k_id * self.cfgs.tiles.tile_k
        b_row = k_row // self.cfgs.rhs_cfgs.quant_block_size
        b_tile_id = b_row // self.cfgs.num_quant_blocks_per_tile_k
        if self.cfgs.rhs_cfgs.has_compact_scale:
            return (group_id, b_tile_id, n_id)
        return (group_id, b_tile_id, 0, n_id)

    def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        is_last_gm = gm_id == (pl.num_programs(1) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        capped_row_end = m_end // self.cfgs.dims.size_lhs_sublane
        last_row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, n_id)


def generate_block_specs(
    metadata_ref: MetadataRef,
    cfgs: GmmConfigs,
    *,
    lhs_scale_cols: int = 0,
) -> tuple[
    tuple[pl.BlockSpec | None, WeightsRef, RoutingRefs],
    pl.BlockSpec | tuple[()],
]:
    """Generates block specs for the given lhs, rhs, routing, and out refs."""

    index_map = IndexMaps(metadata_ref, cfgs)
    bounded_slice_gm = pl.BoundedSlice(cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane)
    num_lanes = pltpu.get_tpu_info().num_lanes

    lhs_block_spec: pl.BlockSpec | None = (
        None
        if cfgs.has_lhs_gather
        else pl.BlockSpec(
            (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
            index_map.lhs_index_map,
        )
    )

    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n),
        index_map.rhs_weight_index_map,
        pipeline_mode=pl.Buffered(buffer_count=3),
    )
    rhs_scale_block_spec = rhs_bias_block_spec = rhs_global_scale_spec = None
    if cfgs.rhs_cfgs.has_bias:
        rhs_bias_block_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n),
            index_map.rhs_bias_index_map,
        )
    if cfgs.rhs_cfgs.has_scale:
        scale_shape = (None, cfgs.num_quant_blocks_per_tile_k, cfgs.tiles.tile_n)
        if not cfgs.rhs_cfgs.has_compact_scale:
            scale_shape = (*scale_shape[:-1], 1, scale_shape[-1])
        rhs_scale_block_spec = pl.BlockSpec(
            scale_shape,
            index_map.rhs_scale_index_map,
        )
    if cfgs.rhs_cfgs.has_global_scale:
        rhs_global_scale_spec = pl.BlockSpec(
            (None, 1, cfgs.tiles.tile_n), index_map.rhs_bias_index_map
        )

    rhs_block_spec = WeightsRef(
        weight=rhs_weight_spec,
        scale=rhs_scale_block_spec,
        bias=rhs_bias_block_spec,
        global_scale=rhs_global_scale_spec,
    )

    lhs_scale_spec = (
        pl.BlockSpec(
            (bounded_slice_gm, cfgs.dims.size_lhs_sublane, lhs_scale_cols),
            index_map.row_meta_index_map,
        )
        if cfgs.lhs_cfgs.has_scale and not cfgs.has_lhs_gather
        else None
    )
    row_lane_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, num_lanes),
        index_map.row_meta_index_map,
    )
    routing_spec = RoutingRefs(
        lhs_scale=lhs_scale_spec,
        lhs_gather_ids=row_lane_spec if cfgs.has_lhs_gather else None,
        unpermute_tok_ids=row_lane_spec if cfgs.has_unpermute else None,
        unpermute_weights=row_lane_spec if cfgs.has_unpermute else None,
    )

    out_block_spec: pl.BlockSpec | tuple[()] = (
        ()
        if cfgs.has_unpermute
        else pl.BlockSpec(
            (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
            index_map.out_index_map,
        )
    )

    return (lhs_block_spec, rhs_block_spec, routing_spec), out_block_spec


# Define kernels.


def inner_kernel(
    # In
    tiled_lhs_ref: jax.Array | None,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k] (or None if gathered)
    tiled_rhs_ref: RhsRef,  # [tile_k, tile_n]
    tiled_routing_ref: RoutingRefs,
    # Out (omitted when fused unpermute writes directly to HBM)
    *out_and_scratches,
    cfgs: GmmConfigs,
    lhs_vmem_ref: jax.Array | None = None,
    lhs_scale_vmem_ref: jax.Array | None = None,
    unpermute_out_hbm_ref: jax.Array | None = None,
):
    """Inner kernel invoked by emit_pipeline to perform matmul.

    tiled_lhs_ref and tiled_out_ref points to rows [m_start:m_end] of lhs and out.
    Additionally, m_start and m_end does not have to align with tile boundaries
    [m_offset:m_offset+tile_m]. Therefore, rows [m_offset:m_start] and
    [m_end:m_offset+tile_m] of tiled_lhs_ref and tiled_out_ref will contain
    invalid data and needs to be masked out.

    When ``cfgs.has_lhs_gather`` is True, LHS rows are gathered directly from
    resident ``lhs_vmem_ref`` (and ``lhs_scale_vmem_ref``) using
    ``tiled_routing_ref.lhs_gather_ids``.
    When ``cfgs.has_unpermute`` is True, outputs are weighted and accumulated
    directly into ``owner_acc_ref`` in FP32 VMEM and written to
    ``unpermute_out_hbm_ref`` once per N-tile at the final ``gm_id``.
    """
    if cfgs.has_unpermute:
        tiled_out_ref = None
        (
            partial_out_ref,
            acc_ref,
            metadata_ref,
            owner_acc_ref,
            owner_out_vmem_ref,
            owner_sem_ref,
        ) = out_and_scratches
    else:
        (
            tiled_out_ref,
            partial_out_ref,
            acc_ref,
            metadata_ref,
        ) = out_and_scratches
        owner_acc_ref = owner_out_vmem_ref = owner_sem_ref = None

    gm_id = pl.program_id(1)
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane

    m_start_local = m_start - m_offset
    m_end_local = m_end - m_offset

    def _matmul(is_first_k_step: bool, is_last_k_step: bool, bucket_m: int):
        tpu_info = pltpu.get_tpu_info()
        mxu_size = tpu_info.mxu_column_size
        num_lanes = tpu_info.num_lanes

        if cfgs.has_unpermute and is_first_k_step:

            @pl.when(gm_id == 0)
            def _zero_owner_acc():
                assert owner_acc_ref is not None
                owner_acc_ref[...] = jnp.zeros_like(owner_acc_ref)

        # Step 1: Input pre-processing.
        tiled_rhs = tiled_rhs_ref.get_weight()
        gathered_lhs_blocks: list[jax.Array] | None = None
        gathered_lhs_scale: jax.Array | None = None
        if cfgs.has_lhs_gather:
            assert tiled_routing_ref.lhs_gather_ids is not None
            assert lhs_vmem_ref is not None
            assert lhs_scale_vmem_ref is not None
            q_block_size = cfgs.lhs_cfgs.quant_block_size
            tiled_tok_ids = tiled_routing_ref.lhs_gather_ids.reshape(-1, num_lanes)[
                :bucket_m
            ]
            iota_m = lax.broadcasted_iota(jnp.int32, (bucket_m, num_lanes), 0)
            row_valid = jnp.logical_and(m_start_local <= iota_m, iota_m < m_end_local)
            safe_tok_ids = jnp.where(row_valid, tiled_tok_ids, -1)
            k_blocks_per_tile = pl.cdiv(cfgs.tiles.tile_k, q_block_size)
            gathered_lhs_acc = [
                jnp.zeros((bucket_m, q_block_size), dtype=jnp.float32)
                for _ in range(k_blocks_per_tile)
            ]
            scale_cols = lhs_scale_vmem_ref.shape[-1]
            scale_acc = jnp.zeros((bucket_m, scale_cols), dtype=jnp.float32)
            for t_start in range(0, cfgs.lhs_num_tokens, num_lanes):
                col_t = t_start + lax.broadcasted_iota(
                    jnp.int32, (bucket_m, num_lanes), 1
                )
                sel_bool = safe_tok_ids == col_t
                sel_lhs = sel_bool.astype(lhs_vmem_ref.dtype)
                sel_scale = sel_bool.astype(lhs_scale_vmem_ref.dtype)
                scale_acc += jnp.matmul(
                    sel_scale,
                    lhs_scale_vmem_ref[pl.ds(t_start, num_lanes), :],
                    preferred_element_type=jnp.float32,
                )
                for b_local in range(k_blocks_per_tile):
                    start_k = b_local * q_block_size
                    gathered_lhs_acc[b_local] += jnp.matmul(
                        sel_lhs,
                        lhs_vmem_ref[
                            pl.ds(t_start, num_lanes),
                            pl.ds(start_k, q_block_size),
                        ],
                        preferred_element_type=jnp.float32,
                    )
            gathered_lhs_blocks = [
                blk.astype(lhs_vmem_ref.dtype) for blk in gathered_lhs_acc
            ]
            gathered_lhs_scale = scale_acc.astype(acc_ref.dtype)
            tiled_lhs = None
        else:
            assert tiled_lhs_ref is not None
            tiled_lhs = tiled_lhs_ref.reshape(-1, cfgs.tiles.tile_k)[:bucket_m]

        # This should only be taken in the case where we don't requantize
        # the scales and thus we need to dequantize inside VMEM to avoid small
        # contracting dimmensions
        rhs_tile_n = tiled_rhs.shape[1]
        rhs_qbs = cfgs.rhs_cfgs.quant_block_size
        if cfgs.rhs_cfgs.should_dequantize_before_matmul:
            tiled_rhs_scale = tiled_rhs_ref.get_scale(replicate_size=rhs_qbs).astype(
                cfgs.lhs_cfgs.dtype
            )
            num_blocks = cfgs.num_quant_blocks_per_tile_k
            tiled_rhs_dequant = tiled_rhs.astype(cfgs.lhs_cfgs.dtype).reshape(
                num_blocks, rhs_qbs, rhs_tile_n
            )
            tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
            tiled_rhs = tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)
            rhs_qbs = cfgs.tiles.tile_k

        valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
        if is_last_k_step and valid_k != 0:
            mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0) < valid_k
            tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)

        # Step 2: Matmul.
        acc_list = []
        if cfgs.lhs_cfgs.has_scale:
            # Pre-quantized LHS path (FP8 LHS + per-block scales, streamed or
            # direct-gathered from VMEM). Skips inline BF16->FP8 quantization.
            q_block_size = cfgs.lhs_cfgs.quant_block_size
            k_id = pl.program_id(2)
            if gathered_lhs_scale is not None:
                tiled_lhs_scale = gathered_lhs_scale
            else:
                assert tiled_routing_ref.lhs_scale is not None
                tiled_lhs_scale = tiled_routing_ref.lhs_scale.reshape(
                    -1, tiled_routing_ref.lhs_scale.shape[-1]
                )[:bucket_m]
            k_blocks_per_tile = pl.cdiv(cfgs.tiles.tile_k, q_block_size)
            scale_iota = lax.broadcasted_iota(jnp.int32, tiled_lhs_scale.shape, 1)
            lhs_block_scales = []
            for b_local in range(k_blocks_per_tile):
                lhs_b_id = k_id * k_blocks_per_tile + b_local
                # Scales are non-negative (absmax / dtype_max), so max over a
                # single-lane mask extracts the exact BF16 scale.
                lhs_block_scales.append(
                    jnp.max(
                        jnp.where(scale_iota == lhs_b_id, tiled_lhs_scale, 0),
                        axis=1,
                        keepdims=True,
                    ).astype(acc_ref.dtype)
                )

            lhs_q_dtype = cast(jnp.dtype, cfgs.lhs_cfgs.quant_dtype)
            preferred_element_type = (
                jnp.float32 if jnp.issubdtype(lhs_q_dtype, jnp.floating) else jnp.int32
            )

            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
                for b_local, start_k in enumerate(
                    range(0, cfgs.tiles.tile_k, q_block_size)
                ):
                    end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)
                    if gathered_lhs_blocks is not None:
                        block_lhs_q = gathered_lhs_blocks[b_local]
                    else:
                        assert tiled_lhs is not None
                        block_lhs_q = tiled_lhs[:, start_k:end_k]
                    block_rhs = tiled_rhs[start_k:end_k, start_n:end_n]

                    if not tpu_info.is_matmul_supported(lhs_q_dtype, block_rhs.dtype):
                        block_rhs = block_rhs.astype(lhs_q_dtype)

                    block_acc = jnp.matmul(
                        block_lhs_q,
                        block_rhs,
                        preferred_element_type=preferred_element_type,
                    ).astype(acc_ref.dtype)
                    block_acc *= lhs_block_scales[b_local]

                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale(
                            replicate_size=bucket_m
                        )[b_id, :, start_n : start_n + col_size]
                        block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

                    acc_n += block_acc
                acc_list.append(acc_n)
        elif not cfgs.lhs_cfgs.should_quantize:
            # Unquantized matmul path.
            assert tiled_lhs is not None
            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
                for start_k in range(0, cfgs.tiles.tile_k, rhs_qbs):
                    end_k = min(cfgs.tiles.tile_k, start_k + rhs_qbs)

                    block_acc = jnp.matmul(
                        tiled_lhs[:, start_k:end_k],
                        tiled_rhs[start_k:end_k, start_n:end_n],
                        preferred_element_type=jnp.float32,
                    ).astype(acc_ref.dtype)

                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale(
                            replicate_size=bucket_m
                        )[b_id, :, start_n : start_n + col_size]
                        block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

                    acc_n += block_acc
                acc_list.append(acc_n)
        else:
            # Quantized matmul path.
            assert tiled_lhs is not None
            lhs_q_dtype = cast(jnp.dtype, cfgs.lhs_cfgs.quant_dtype)
            q_block_size = cfgs.lhs_cfgs.quant_block_size

            if jnp.issubdtype(lhs_q_dtype, jnp.floating):
                dtype_max = float(jnp.finfo(lhs_q_dtype).max)
                preferred_element_type = jnp.float32
            else:
                dtype_max = float(jnp.iinfo(lhs_q_dtype).max)
                preferred_element_type = jnp.int32

            # Without n outer loop, result of quantized matmul becomes available only
            # at the last iteration of the loop. This means [tile_m, tile_n] value
            # needs to be stored until the last iteration. By adding n outer loop,
            # result of [tile_m, mxu_size] becomes available at the end of every k
            # inner loop which can be used to pipeline subsequent VPU or VST ops with
            # MXU ops for the next [tile_m, mxu_size].
            for start_n in range(0, rhs_tile_n, mxu_size):
                end_n = min(rhs_tile_n, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((bucket_m, col_size), dtype=acc_ref.dtype)
                for start_k in range(0, cfgs.tiles.tile_k, q_block_size):
                    end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)

                    block_lhs = tiled_lhs[:, start_k:end_k]
                    block_rhs = tiled_rhs[start_k:end_k, start_n:end_n]

                    # Perform lhs quantization. Note that for every block_lhs,
                    # same computation will be performed tiles_n//mxu_size times.
                    # But we can let compiler perform CSE and avoid recomputation.
                    block_abs_max = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True)
                    block_scale = block_abs_max / dtype_max

                    # If block_scale=0, it will cause division by zero and return either
                    # NaN or Inf. Since this can cause numeric issue when downcasting to
                    # quantized value, we convert them into 0.
                    block_scale_inv = jnp.where(block_scale == 0, 0, 1 / block_scale)
                    # Convert lhs into quantized dtype.
                    block_lhs_q = (block_lhs * block_scale_inv).astype(lhs_q_dtype)

                    # Unlike unquantized path, compiler may not perform implicit type
                    # conversion due to numeric concerns. As this can cause unsupported
                    # matmul error, explicit type conversion is performed.
                    if not tpu_info.is_matmul_supported(lhs_q_dtype, block_rhs.dtype):
                        block_rhs = block_rhs.astype(lhs_q_dtype)

                    block_acc = jnp.matmul(
                        block_lhs_q,
                        block_rhs,
                        preferred_element_type=preferred_element_type,
                    ).astype(acc_ref.dtype)

                    block_acc *= block_scale.astype(acc_ref.dtype)

                    # Apply rhs subchannel scale per quant block.
                    if cfgs.rhs_cfgs.should_dequantize_after_matmul:
                        b_id = start_k // rhs_qbs
                        rhs_scale_replicated = tiled_rhs_ref.get_scale(
                            replicate_size=bucket_m
                        )[b_id, :, start_n : start_n + col_size]
                        block_acc *= rhs_scale_replicated.astype(acc_ref.dtype)

                    acc_n += block_acc
                acc_list.append(acc_n)
        acc = jnp.concatenate(acc_list, axis=1)

        # Step 3: Output post-processing.
        if not is_first_k_step:
            acc += acc_ref[...]
        acc_m = acc.shape[0]

        if is_last_k_step:
            if cfgs.rhs_cfgs.has_global_scale:
                # A per-output-channel scale commutes with the K reduction.
                acc = acc.astype(jnp.float32) * tiled_rhs_ref.get_global_scale()
            if cfgs.rhs_cfgs.has_bias:
                tiled_rhs_bias = tiled_rhs_ref.get_bias()
                acc += tiled_rhs_bias.astype(acc.dtype)

            acc = apply_act_fn(acc, cfgs.fuse_act)

            # Mask out rows that does not belong to the current group.
            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
            acc_masked = jnp.where(mask, acc, 0)

            if cfgs.has_unpermute:
                assert owner_acc_ref is not None
                assert owner_out_vmem_ref is not None
                assert owner_sem_ref is not None
                assert unpermute_out_hbm_ref is not None
                assert tiled_routing_ref.unpermute_tok_ids is not None
                assert tiled_routing_ref.unpermute_weights is not None
                acc_bf16 = acc_masked.astype(jnp.bfloat16)
                tiled_tok_ids = tiled_routing_ref.unpermute_tok_ids.reshape(
                    -1, num_lanes
                )[:bucket_m]
                tiled_wts = tiled_routing_ref.unpermute_weights.reshape(-1, num_lanes)[
                    :bucket_m
                ]
                iota_meta = lax.broadcasted_iota(jnp.int32, (bucket_m, num_lanes), 0)
                row_valid = jnp.logical_and(
                    m_start_local <= iota_meta, iota_meta < m_end_local
                )
                padded_unperm = owner_acc_ref.shape[0]
                for t_start in range(0, padded_unperm, num_lanes):
                    col_t = t_start + lax.broadcasted_iota(
                        jnp.int32, (bucket_m, num_lanes), 1
                    )
                    sel_t = (
                        jnp.where(
                            jnp.logical_and(tiled_tok_ids == col_t, row_valid),
                            tiled_wts,
                            0,
                        )
                        .astype(jnp.bfloat16)
                        .T
                    )
                    for n_col in range(0, cfgs.tiles.tile_n, mxu_size):
                        n_end = min(cfgs.tiles.tile_n, n_col + mxu_size)
                        n_w = n_end - n_col
                        owner_acc_ref[pl.ds(t_start, num_lanes), pl.ds(n_col, n_w)] += (
                            jnp.matmul(
                                sel_t,
                                acc_bf16[:, n_col:n_end],
                                preferred_element_type=jnp.float32,
                            )
                        )

                @pl.when(gm_id == pl.num_programs(1) - 1)
                def _store_unpermute():
                    n_id = pl.program_id(0)
                    owner_out_vmem_ref[...] = owner_acc_ref[...].astype(cfgs.out_dtype)
                    copy = pltpu.make_async_copy(
                        owner_out_vmem_ref,
                        unpermute_out_hbm_ref.at[
                            :, pl.ds(n_id * cfgs.tiles.tile_n, cfgs.tiles.tile_n)
                        ],
                        owner_sem_ref.at[0],
                    )
                    copy.start()
                    copy.wait()
            else:
                assert tiled_out_ref is not None
                # Write the final output to the output ref.
                tiled_out_2d_ref = tiled_out_ref.reshape(-1, cfgs.tiles.tile_n)
                tiled_out_2d_ref[:acc_m] = acc_masked.astype(tiled_out_ref.dtype)

                # If this is the first tile for grid[n_id, :, :], we initialize the
                # partial out to zeros. Otherwise, partial out from last tile of
                # grid[n_id-1, :, :] can be used and cause numeric issues.
                partial_out_zeros = jnp.zeros_like(partial_out_ref)

                # Accumulate the partial output from the previous step.
                tiled_out_ref[0] += jnp.where(
                    gm_id == 0, partial_out_zeros, partial_out_ref[...]
                )

                last_row = m_end_local // cfgs.dims.size_lhs_sublane
                partial_out_ref[...] = jnp.where(
                    m_end_local % cfgs.dims.size_lhs_sublane == 0,
                    partial_out_zeros,
                    tiled_out_ref[last_row],
                )
        else:
            acc_ref[:acc_m] = acc

    def run_matmul_step(bucket_idx: int):
        bucket_m = cfgs.tiles.bucket_base * (bucket_idx + 1)

        @jax.named_scope(f"bm{bucket_m}_first_last")
        def matmul_first_last():
            _matmul(is_first_k_step=True, is_last_k_step=True, bucket_m=bucket_m)

        @jax.named_scope(f"bm{bucket_m}_first")
        def matmul_first():
            _matmul(is_first_k_step=True, is_last_k_step=False, bucket_m=bucket_m)

        @jax.named_scope(f"bm{bucket_m}_mid")
        def matmul_mid():
            _matmul(is_first_k_step=False, is_last_k_step=False, bucket_m=bucket_m)

        @jax.named_scope(f"bm{bucket_m}_last")
        def matmul_last():
            _matmul(is_first_k_step=False, is_last_k_step=True, bucket_m=bucket_m)

        num_k = pl.num_programs(2)
        k_id = pl.program_id(2)
        is_first_k_step = k_id == 0
        is_last_k_step = k_id == (num_k - 1)

        if bucket_m == cfgs.tiles.tile_m:
            lax.cond(
                is_first_k_step,
                lambda: lax.cond(is_last_k_step, matmul_first_last, matmul_first),
                lambda: lax.cond(is_last_k_step, matmul_last, matmul_mid),
            )
        else:
            # Partial buckets always have a single K step: calculate_tiling keeps
            # one bucket when K is split, and gmm_v2 rejects such explicit tiles.
            matmul_first_last()

    branches = []
    for bucket_idx in range(cfgs.tiles.tile_m // cfgs.tiles.bucket_base):
        branches.append(functools.partial(run_matmul_step, bucket_idx=bucket_idx))
    bucket_idx = (jnp.maximum(m_end_local, 1) - 1) // cfgs.tiles.bucket_base
    lax.switch(bucket_idx, branches)


def fill_metadata(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
) -> jax.Array:
    """Fills the metadata for the given lhs group sizes and group offset.

    Iterates over the lhs group sizes and if the group id is valid, determines
    the number of gm tiles that are needed to process the current group. Then,
    it fills starting and ending offset (gm_id_to_m_offset), and the group id
    (gm_id_to_group_id) for each gm tile.

    Args:
        lhs_group_sizes_ref: The group sizes of lhs.
        group_offset_ref: Offset of the first group to process.
        metadata_ref: Metadata that is used to determine the group id and m offsets
            for each gmm tile.
        cfgs: GmmConfigs.

    Returns:
        The number of gm tiles to process lhs with given group offset.
    """

    group_offset = group_offset_ref[0]
    max_num_group = group_offset + cfgs.dims.size_group
    metadata_ref.gm_id_to_m_offset[0] = 0

    @jax.named_scope("inner_tm_loop")
    def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id):
        local_offset = curr_m_offset % cfgs.dims.size_lhs_sublane
        tm_size = jnp.minimum(
            cfgs.tiles.tile_m - local_offset, end_m_offset - curr_m_offset
        )

        metadata_ref.gm_id_to_group_id[tm_id] = group_id

        next_m_offset = curr_m_offset + tm_size
        metadata_ref.gm_id_to_m_offset[tm_id] = curr_m_offset
        metadata_ref.gm_id_to_m_offset[tm_id + 1] = next_m_offset

        return next_m_offset

    @jax.named_scope("outer_group_loop")
    def outer_group_loop(lhs_group_id, carry):
        num_gm, start_m_offset = carry

        group_id = lhs_group_id - group_offset
        group_size = lhs_group_sizes_ref[lhs_group_id]
        end_m_offset = start_m_offset + group_size

        # Assume following arguments:
        # - size_lhs_sublane & tile_m = 4
        # - group_size = 3
        # - start_m_offset = 7
        #
        # If we visualize it, it will look like this where:
        # - |: denotes boundaries between sublanes
        # - 0: denotes values for other groups
        # - 1: denotes values for the current group
        # | 0 0 0 0 | 0 0 0 1 | 1 1 0 0 |
        #
        # In this example, we see that we require processing 2 m tiles.
        # But, performing a naive cdiv(group_size, tile_m) will return 1.
        # Instead, adding local_offset will give us the correct value.
        local_offset = start_m_offset % cfgs.dims.size_lhs_sublane
        aligned_group_size = group_size + local_offset
        curr_num_gm = pl.cdiv(aligned_group_size, cfgs.tiles.tile_m)

        # We need to handle cases where we should not process the group.
        # 1. Even if group_size is 0, if local_offset is not 0, cdiv will return 1.
        # 2. If group comes before the group_offset, we should not process it.
        should_process = jnp.logical_and(group_size > 0, group_id >= 0)
        curr_num_gm = jnp.where(should_process, curr_num_gm, 0)
        next_num_gm = num_gm + curr_num_gm

        tm_loop_fn = functools.partial(
            inner_tm_loop,
            end_m_offset=end_m_offset,
            group_id=group_id,
        )
        lax.fori_loop(num_gm, next_num_gm, tm_loop_fn, start_m_offset)

        return next_num_gm, end_m_offset

    num_gm, _ = lax.fori_loop(0, max_num_group, outer_group_loop, (0, 0))
    return num_gm


def zero_out_start(
    out_ref: jax.Array,  # [size_m, size_n]
    zero_ref: jax.Array,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array,  # [1]
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    dims: Dimensions,
):
    """Zero out output rows that are not used in the computation."""

    num_lanes = pltpu.get_tpu_info().num_lanes
    assert num_lanes == zero_ref.shape[-1]
    zero_ref[...] = jnp.zeros_like(zero_ref)

    zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, num_lanes)
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
    row_size = zero_dma.shape[0]

    compute_start = metadata_ref.gm_id_to_m_offset[0]
    compute_end = metadata_ref.gm_id_to_m_offset[num_gm]

    left_zero_start = 0
    left_zero_end = compute_start // dims.size_lhs_sublane
    left_zero_size = left_zero_end - left_zero_start
    left_num_loops = pl.cdiv(left_zero_size, row_size)

    right_zero_start = pl.cdiv(compute_end, dims.size_lhs_sublane)
    right_zero_end = out_dma.shape[0]
    right_zero_size = right_zero_end - right_zero_start
    right_num_loops = pl.cdiv(right_zero_size, row_size)

    def fill_zero(i, zero_size, *, start, end):
        dma_start = start + i * row_size
        dma_end = jnp.minimum(dma_start + row_size, end)
        dma_size = dma_end - dma_start

        # Static loop. Will be unrolled during compile time.
        for n_start in range(0, out_dma.shape[-1], num_lanes):
            n_end = n_start + num_lanes
            pltpu.make_async_copy(
                src_ref=zero_dma.at[pl.ds(0, dma_size)],
                dst_ref=out_dma.at[pl.ds(dma_start, dma_size), :, n_start:n_end],
                sem=semaphore_ref.at[0],
            ).start(priority=1)

        return zero_size + dma_size

    @jax.named_scope("left_fill_zero")
    def left_fill_zero(i, zero_size):
        return fill_zero(i, zero_size, start=left_zero_start, end=left_zero_end)

    @jax.named_scope("right_fill_zero")
    def right_fill_zero(i, zero_size):
        return fill_zero(i, zero_size, start=right_zero_start, end=right_zero_end)

    zero_size = lax.fori_loop(0, left_num_loops, left_fill_zero, 0)
    zero_size = lax.fori_loop(0, right_num_loops, right_fill_zero, zero_size)
    return zero_size


def zero_out_end(
    out_ref: jax.Array,  # [size_m, size_n]
    semaphore_ref: jax.Array,  # [1]
    zero_size: jax.Array,
    *,
    dims: Dimensions,
):
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
    pltpu.make_async_copy(
        src_ref=out_dma.at[pl.ds(0, zero_size)],
        dst_ref=out_dma.at[pl.ds(0, zero_size)],
        sem=semaphore_ref.at[0],
    ).wait()


def kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: jax.Array,  # [size_m, size_k] or [padded_num_tokens, size_k] VMEM
    rhs_ref: WeightsRef,  # [size_group, size_k, size_n]
    routing_ref: RoutingRefs,
    # Out
    out_ref: jax.Array,  # [size_m, size_n] or [padded_unpermute_tokens, aligned_n]
    # Scratch memory
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    zero_ref: jax.Array | None,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array | None,  # [1]
    owner_acc_ref: jax.Array | None,  # [padded_unpermute_tokens, tile_n] f32
    owner_out_vmem_ref: jax.Array | None,  # [padded_unpermute_tokens, tile_n]
    owner_sem_ref: jax.Array | None,  # [1]
    *,
    cfgs: GmmConfigs,
):
    """Entry point for GMM kernel.

    Computes metadata to determine which rows of lhs needs processing and how
    they will be tiled. And then, invoke inner kernel using metadata.
    """

    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)
    sublane = cfgs.dims.size_lhs_sublane

    if cfgs.rhs_cfgs.should_unpack:
        rhs_weight = rhs_ref.weight.bitcast(cfgs.rhs_cfgs.quant_dtype)
        rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)
    if cfgs.rhs_cfgs.has_compact_scale:
        assert rhs_ref.scale is not None
        rhs_scale = rhs_ref.scale.bitcast(jnp.float8_e4m3fn)
        rhs_ref = dataclasses.replace(rhs_ref, scale=rhs_scale)

    # Fill metadata buffer and return number of group & m iterations.
    num_gm = fill_metadata(
        lhs_group_sizes_ref,
        group_offset_ref,
        metadata_ref,
        cfgs=cfgs,
    )

    if cfgs.zero_init and not cfgs.has_unpermute:
        zero_size = zero_out_start(
            out_ref,
            cast(jax.Array, zero_ref),
            cast(jax.Array, semaphore_ref),
            metadata_ref,
            num_gm,
            dims=cfgs.dims,
        )

    lhs_scale_cols = (
        routing_ref.lhs_scale.shape[-1]
        if routing_ref.lhs_scale is not None and not cfgs.has_lhs_gather
        else 0
    )
    (lhs_spec, rhs_spec, routing_spec), out_spec = generate_block_specs(
        metadata_ref, cfgs, lhs_scale_cols=lhs_scale_cols
    )

    if cfgs.fuse_act is not None:
        rhs_up_ref = jax.tree.map(lambda x: x.at[..., cfgs.out_size_n :], rhs_ref)
        rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)

        rhs_spec = FusedWeightsRef(
            gate=rhs_spec,
            up=rhs_spec,
        )

    def _reshape_row_meta(ref):
        return None if ref is None else ref.reshape(-1, sublane, ref.shape[-1])

    routing_in = RoutingRefs(
        lhs_scale=(
            None if cfgs.has_lhs_gather else _reshape_row_meta(routing_ref.lhs_scale)
        ),
        lhs_gather_ids=_reshape_row_meta(routing_ref.lhs_gather_ids),
        unpermute_tok_ids=_reshape_row_meta(routing_ref.unpermute_tok_ids),
        unpermute_weights=_reshape_row_meta(routing_ref.unpermute_weights),
    )

    lhs_in = (
        None if cfgs.has_lhs_gather else lhs_ref.reshape(-1, sublane, lhs_ref.shape[-1])
    )

    # Execute the inner kernel.
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            inner_kernel,
            cfgs=cfgs,
            lhs_vmem_ref=lhs_ref if cfgs.has_lhs_gather else None,
            lhs_scale_vmem_ref=routing_ref.lhs_scale if cfgs.has_lhs_gather else None,
            unpermute_out_hbm_ref=out_ref if cfgs.has_unpermute else None,
        ),
        grid=(num_n, num_gm, num_k),
        in_specs=(lhs_spec, rhs_spec, routing_spec),
        out_specs=out_spec,
    )

    if cfgs.has_unpermute:
        scratches = [
            partial_out_ref,
            acc_ref,
            metadata_ref,
            owner_acc_ref,
            owner_out_vmem_ref,
            owner_sem_ref,
        ]
        pipeline_fn(lhs_in, rhs_ref, routing_in, scratches=scratches)

        @pl.when(num_gm == 0)
        def _zero_unpermute_out():
            assert owner_out_vmem_ref is not None
            assert owner_sem_ref is not None
            owner_out_vmem_ref[...] = jnp.zeros_like(owner_out_vmem_ref)
            for n_id in range(num_n):
                copy = pltpu.make_async_copy(
                    owner_out_vmem_ref,
                    out_ref.at[:, pl.ds(n_id * cfgs.tiles.tile_n, cfgs.tiles.tile_n)],
                    owner_sem_ref.at[0],
                )
                copy.start()
                copy.wait()
    else:
        out_in = out_ref.reshape(-1, sublane, out_ref.shape[-1])
        scratches = [partial_out_ref, acc_ref, metadata_ref]
        pipeline_fn(lhs_in, rhs_ref, routing_in, out_in, scratches=scratches)

        if cfgs.zero_init:
            zero_out_end(
                out_ref, cast(jax.Array, semaphore_ref), zero_size, dims=cfgs.dims
            )


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    *,
    bucket_base_override: int | None = None,
    max_num_buckets_override: int | None = None,
    out_dtype: jnp.dtype | None = None,
    fixed_vmem_bytes: int = 0,
    unpermute_padded_tokens: int = 0,
) -> TileSizes:
    """Calculate optimal tile sizes for GMM kernel."""

    lhs_dtype = lhs_cfgs.dtype
    rhs_dtype = rhs_cfgs.quant_dtype or rhs_cfgs.dtype

    lhs_bits = jax.dtypes.itemsize_bits(lhs_dtype)
    rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)

    if bucket_base_override is not None:
        tile_m = min(bucket_base_override, dims.size_m)
    else:
        # When using bf16 for lhs and rhs, 128 is the largest tile_m value that is
        # safe to use for most scenarios. But if lower bitwidth is used, we need
        # to tweak tile_m to account for using faster hardware unit.
        # TODO: Account for different TPU hardware specs.
        bf16_bf16_tile_m = 128
        rhs_mod = min(pl.cdiv(16, rhs_bits), 2)
        tile_m = bf16_bf16_tile_m // rhs_mod
        if lhs_cfgs.should_quantize:
            tile_m *= 2
        tile_m = min(tile_m, dims.size_m)

    # To avoid stalling MXU, we add some buffer room where tile_n cannot go
    # smaller than 2x of mxu_column_size.
    tile_n_limit = pltpu.get_tpu_info().mxu_column_size * 2
    tile_n_limit = min(tile_n_limit, dims.size_n)

    size_n_per_rhs = dims.size_n
    fuse_act_factor = 1
    if fuse_act is not None:
        # When computing activation function, rhs is concatenated along dim n.
        fuse_act_factor = 2
        size_n_per_rhs //= fuse_act_factor
        tile_n_limit //= fuse_act_factor

    def _is_tile_k_quant_block_compatible(tk: int) -> bool:
        return (
            tk % rhs_cfgs.quant_block_size == 0 or rhs_cfgs.quant_block_size % tk == 0
        )

    # Initialize tile_k and tile_n to their maximum valid values.
    num_k_tiles = num_n_tiles = 1
    num_lanes = pltpu.get_tpu_info().num_lanes
    tile_k = align_to(dims.size_k, num_lanes)
    tile_n = align_to(size_n_per_rhs, num_lanes)
    resolved_out_dtype = out_dtype if out_dtype is not None else lhs_cfgs.dtype
    out_dtype_bytes = jax.dtypes.itemsize_bits(resolved_out_dtype) // 8

    def _gmm_vmem_estimate(tm: int, tn: int, tk: int) -> int:
        # 1. LHS tile (double-buffered HBM load, or fixed resident VMEM if gathered)
        lhs_tile_bytes = lhs_bits // 8
        lhs_vmem = 0 if fixed_vmem_bytes > 0 else 2 * tm * tk * lhs_tile_bytes
        # If LHS is quantized on-the-fly, we need an extra single-buffered cast
        # buffer in VMEM.
        if lhs_cfgs.should_quantize:
            lhs_quant_bits = jax.dtypes.itemsize_bits(
                cast(jnp.dtype, lhs_cfgs.quant_dtype)
            )
            lhs_vmem += tm * tk * (lhs_quant_bits // 8)
        elif lhs_cfgs.has_scale:
            # Streamed or gathered scale metadata.
            lhs_vmem += 2 * tm * num_lanes * 2

        # 2. RHS tile (triple-buffered, includes scale and bias if present)
        # If fuse_act is enabled, we have both gate and up weights,
        # so RHS memory is doubled.
        rhs_weight_vmem = tk * tn * rhs_bits // 8
        rhs_scale_vmem = 0
        if rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None:
            num_quant_blocks_per_tile_k = pl.cdiv(tk, rhs_cfgs.quant_block_size)
            # Compact E4M3 block scales stay one byte in VMEM.
            scale_bytes = 1 if rhs_cfgs.has_compact_scale else 4
            rhs_scale_vmem = num_quant_blocks_per_tile_k * tn * scale_bytes
        # FP32 per-channel inputs of shape [1, tn]: the bias and the global scale.
        num_per_channel = int(rhs_cfgs.has_bias) + int(rhs_cfgs.has_global_scale)
        rhs_per_channel_vmem = num_per_channel * tn * 4
        rhs_vmem = fuse_act_factor * (
            3 * rhs_weight_vmem + 2 * rhs_scale_vmem + 2 * rhs_per_channel_vmem
        )

        # 3. Accumulator
        acc_cols = fuse_act_factor * tn
        acc_dtype_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4
        acc_vmem = tm * acc_cols * acc_dtype_bytes

        # 4. Output tile (double-buffered) or fused unpermute owner VMEM buffers
        if unpermute_padded_tokens > 0:
            out_vmem = unpermute_padded_tokens * tn * (4 + out_dtype_bytes)
            # Double-buffered tok_ids (i32) + weights (bf16) metadata.
            out_vmem += 2 * tm * num_lanes * (4 + 2)
        else:
            out_vmem = 2 * tm * tn * out_dtype_bytes

        return fixed_vmem_bytes + lhs_vmem + rhs_vmem + acc_vmem + out_vmem

    # Multiple k tiles will introduce accumulation overhead. Thus, we first try
    # to fit the tensors into vmem by only adjusting tile_n.

    # Decrease tile_n until total memory fits in vmem limit.
    while (
        _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
        and tile_n > tile_n_limit
    ):
        num_n_tiles += 1
        tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

    # If decreasing tile_n is no longer possible, we decrease tile_k instead.
    if tile_n < tile_n_limit:
        num_n_tiles -= 1
        tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

    # Decrease tile_k until total memory fits in vmem limit and tile_k is valid,
    # also when tile_n stopped exactly at its limit.
    if _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes:
        while (
            _gmm_vmem_estimate(tile_m, tile_n, tile_k) > vmem_limit_bytes
            or not _is_tile_k_quant_block_compatible(tile_k)
        ) and tile_k > num_lanes:
            num_k_tiles += 1
            tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

    if rhs_cfgs.has_compact_scale:
        qbs = cast(int, rhs_cfgs.quant_block_size)
        if not compact_scale_tile_fits(tile_k, qbs, dims.size_k):
            # Split K evenly into tiles that hold a multiple of the uint8 sublane
            # tiling in quant blocks, none larger than the tile_k chosen above.
            step = math.lcm(
                num_lanes, qbs * pltpu.get_tpu_info().get_sublane_tiling(jnp.uint8)
            )
            max_tile_k = tile_k // step * step
            if max_tile_k == 0:
                raise ValueError(
                    f"No tile_k for compact E4M3 scales with size_k={dims.size_k} "
                    f"and quant block size {qbs}: a tile must hold all of K's "
                    f"blocks or a multiple of {step} rows"
                )
            num_k_tiles = pl.cdiv(dims.size_k, max_tile_k)
            tile_k = align_to(pl.cdiv(dims.size_k, num_k_tiles), step)

    if tile_n == 0 or tile_k == 0:
        final_estimate = _gmm_vmem_estimate(tile_m, tile_n, tile_k)
        raise ValueError(
            f"Could not find valid tile sizes for {dims=} and"
            f" {final_estimate=} (limit: {vmem_limit_bytes})."
        )

    # TODO: max number of bucket was chosen empirically.
    # Revisit the value to be based on number of instruction memory size.
    # Partial-M buckets are only correct with a single K step (see
    # run_matmul_step), so a split K keeps one bucket.
    base_max_buckets = (
        max_num_buckets_override if max_num_buckets_override is not None else 4
    )
    max_num_buckets = base_max_buckets if pl.cdiv(dims.size_k, tile_k) == 1 else 1
    bucket_base = tile_m
    for _ in range(1, max_num_buckets):
        new_tile_m = tile_m + bucket_base
        if new_tile_m > dims.size_m:
            break
        if _gmm_vmem_estimate(new_tile_m, tile_n, tile_k) > vmem_limit_bytes:
            break
        tile_m = new_tile_m

    return TileSizes(
        tile_m=tile_m, tile_k=tile_k, tile_n=tile_n, bucket_base=bucket_base
    )


def validate_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    fuse_act: str | None = None,
    packing_factor: int = 1,
    *,
    routed_size_m: int | None = None,
    sublane_dtype: jnp.dtype | None = None,
) -> Dimensions:
    """Validates the inputs for the GMM kernel."""

    size_m = routed_size_m if routed_size_m is not None else lhs.shape[0]
    size_group, size_k, size_n = rhs.shape
    size_k *= packing_factor
    size_lhs_group = group_sizes.shape[0]

    assert size_group <= size_lhs_group
    assert lhs.ndim == 2 and lhs.shape[1] == size_k
    if routed_size_m is None:
        assert lhs.shape[0] == size_m
    assert rhs.shape == (size_group, size_k // packing_factor, size_n)
    if rhs_bias is not None:
        assert rhs_bias.shape == (size_group, 1, size_n)
    if rhs_scale is not None:
        num_quant_blocks = rhs_scale.shape[1]
        scale_shape = (size_group, num_quant_blocks, 1, size_n)
        if rhs_scale.dtype == jnp.uint8 and rhs_scale.ndim == 3:
            scale_shape = (size_group, num_quant_blocks, size_n)
        assert rhs_scale.shape == scale_shape
        assert size_k % num_quant_blocks == 0

    assert group_offset.shape == (1,)

    resolved_sublane_dtype = sublane_dtype if sublane_dtype is not None else lhs.dtype
    size_lhs_sublane = _get_lhs_sublane_size(resolved_sublane_dtype, size_m)
    if fuse_act is not None:
        num_lanes = pltpu.get_tpu_info().num_lanes
        if size_n % (2 * num_lanes) != 0:
            raise ValueError(
                f"{size_n=} should be divisible by 2 * num_lanes when fuse_act is "
                "enabled since we need to split n dimension for gate and up."
            )

    return Dimensions(
        size_m=size_m,
        size_k=size_k,
        size_n=size_n,
        size_group=size_group,
        size_lhs_group=size_lhs_group,
        size_lhs_sublane=size_lhs_sublane,
    )


def get_cost_estimate(cfgs: GmmConfigs):
    """Returns the cost estimate for the GMM kernel."""

    dims = cfgs.dims
    lhs_dtype = cfgs.lhs_cfgs.quant_dtype or cfgs.lhs_cfgs.dtype
    rhs_dtype = cfgs.rhs_cfgs.quant_dtype or cfgs.rhs_cfgs.dtype

    # We use bits for rhs since it could sub-byte dtype like int4.
    rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)
    fp32_bytes = jnp.dtype(jnp.float32).itemsize

    # TODO: Add compute flops for quant, dequant, and bias.
    flops = 2 * dims.size_m * dims.size_k * dims.size_n

    lhs_bytes = dims.size_m * dims.size_k * lhs_dtype.itemsize

    rhs_size = dims.size_group * dims.size_k * dims.size_n
    rhs_bytes = rhs_size * rhs_bits // 8
    if cfgs.rhs_cfgs.has_scale:
        num_quant_blocks = pl.cdiv(dims.size_k, cfgs.rhs_cfgs.quant_block_size)
        scale_bytes = 1 if cfgs.rhs_cfgs.has_compact_scale else fp32_bytes
        rhs_bytes += dims.size_group * num_quant_blocks * dims.size_n * scale_bytes
    if cfgs.rhs_cfgs.has_global_scale:
        rhs_bytes += dims.size_group * dims.size_n * fp32_bytes
    if cfgs.rhs_cfgs.has_bias:
        rhs_bytes += dims.size_group * dims.size_n * fp32_bytes

    out_bytes = dims.size_m * cfgs.out_size_n * cfgs.out_dtype.itemsize

    total_bytes = lhs_bytes + rhs_bytes + out_bytes

    return pl.CostEstimate(
        flops=flops,
        bytes_accessed=total_bytes,
        transcendentals=0,
    )


def get_scope_name(cfgs: GmmConfigs) -> str:
    dims = cfgs.dims
    tiles = cfgs.tiles
    suffix = ""
    if cfgs.has_lhs_gather:
        suffix += f"-gather_{cfgs.lhs_num_tokens}"
    elif cfgs.lhs_cfgs.has_scale:
        suffix += "-preq"
    if cfgs.has_unpermute:
        suffix += f"-unperm_{cfgs.unpermute_num_tokens}"
    if tiles.bucket_base != 128 and tiles.tile_m != tiles.bucket_base:
        suffix += f"-bb_{tiles.bucket_base}"
    return (
        f"gmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}-act_{cfgs.fuse_act}"
        f"-n_{dims.size_n}-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}{suffix}"
    )


def make_gmm_configs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    *,
    tile_info: TileSizes | TileFn,
    vmem_limit_bytes: int,
    out_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
    maybe_quantize_lhs: bool,
    zero_initialize: bool,
    fuse_act: str | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    rhs_global_scale: jax.Array | None = None,
    lhs_scale_num_blocks: int | None = None,
    routed_size_m: int | None = None,
    has_lhs_gather: bool = False,
    lhs_num_tokens: int = 0,
    unpermute_num_tokens: int | None = None,
    bucket_base_override: int | None = None,
):
    """Fills the GMM config for the GMM kernel."""

    packing_factor = get_packing_factor(rhs.dtype, rhs_quant_dtype)
    resolved_out_dtype = (
        jnp.dtype(out_dtype)
        if out_dtype is not None
        else (jnp.bfloat16.dtype if lhs_scale_num_blocks is not None else lhs.dtype)
    )
    sublane_dtype = resolved_out_dtype if has_lhs_gather else lhs.dtype

    dims = validate_inputs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        fuse_act,
        packing_factor,
        routed_size_m=routed_size_m,
        sublane_dtype=sublane_dtype,
    )

    if rhs_scale is not None:
        has_scale = True
        rhs_quant_dtype = rhs_quant_dtype or rhs.dtype
        num_blocks = rhs_scale.shape[1]
        block_size = dims.size_k // num_blocks
    else:
        has_scale = False
        block_size = dims.size_k

    rhs_cfgs = InputConfigs(
        quant_dtype=rhs_quant_dtype,
        quant_block_size=block_size,
        dtype=rhs.dtype,
        has_bias=rhs_bias is not None,
        has_scale=has_scale,
        has_global_scale=rhs_global_scale is not None,
        has_compact_scale=(
            rhs_scale is not None
            and rhs_scale.ndim == 3
            and rhs_scale.dtype == jnp.uint8
        ),
    )

    if lhs_scale_num_blocks is not None:
        assert dims.size_k % lhs_scale_num_blocks == 0, (
            f"size_k={dims.size_k} must be divisible by "
            f"lhs_scale_num_blocks={lhs_scale_num_blocks}"
        )
        lhs_cfgs = InputConfigs(
            quant_dtype=lhs.dtype,
            quant_block_size=dims.size_k // lhs_scale_num_blocks,
            dtype=lhs.dtype,
            has_scale=True,
        )
    else:
        lhs_q_dtype = None
        if maybe_quantize_lhs and rhs_cfgs.should_dequantize_after_matmul:
            # Choose lhs quantization dtype based on TPU hardware support.
            is_rhs_float = jnp.issubdtype(
                cast(jnp.dtype, rhs_quant_dtype), jnp.floating
            )
            tpu_info = pltpu.get_tpu_info()
            # Check if there is hardware compute support for rhs dtype group.
            if tpu_info.fp8_ops_per_second > 0:
                # Special handling for 4-bit integer rhs as it can be converted to fp8
                # without a numeric issues. Note that this is not the case for 4-bit
                # floating rhs as conversion to int8 will cause numeric issues.
                is_rhs_4bits = (
                    jax.dtypes.itemsize_bits(cast(jnp.dtype, rhs_quant_dtype)) == 4
                )
                if is_rhs_float or is_rhs_4bits:
                    lhs_q_dtype = jnp.float8_e4m3fn.dtype
            if tpu_info.int8_ops_per_second > 0 and not is_rhs_float:
                lhs_q_dtype = jnp.int8.dtype

        lhs_cfgs = InputConfigs(
            quant_dtype=lhs_q_dtype,
            # Input quantization involves reading all elements in a block to compute
            # scale value. Since this operation is very memory intensive, we use a
            # block size that is small enough to minimize memory overhead but large
            # enough to minimize compute overhead of quantization.
            quant_block_size=512,
            dtype=lhs.dtype,
        )

    if acc_dtype is None:
        if lhs_cfgs.quant_dtype is None:
            acc_dtype = jnp.float32.dtype
        else:
            # Input quantization requires elementwise ops which can put pressure on
            # VPUs. Using faster bf16 hardware during accumulation can help offset the
            # pressure.
            acc_dtype = jnp.bfloat16.dtype

    num_lanes = pltpu.get_tpu_info().num_lanes
    fixed_vmem_bytes = 0
    if has_lhs_gather:
        lhs_elem_bytes = jax.dtypes.itemsize_bits(lhs.dtype) // 8
        fixed_vmem_bytes = lhs_num_tokens * (
            dims.size_k * lhs_elem_bytes + num_lanes * 2
        )
    unpermute_padded_tokens = (
        align_to(unpermute_num_tokens, num_lanes)
        if unpermute_num_tokens is not None
        else 0
    )

    if isinstance(tile_info, TileSizes):
        tiles = tile_info
    elif tile_info is calculate_tiling:
        tiles = calculate_tiling(
            dims,
            lhs_cfgs,
            rhs_cfgs,
            vmem_limit_bytes,
            fuse_act,
            bucket_base_override=bucket_base_override,
            out_dtype=resolved_out_dtype,
            fixed_vmem_bytes=fixed_vmem_bytes,
            unpermute_padded_tokens=unpermute_padded_tokens,
        )
    else:
        tiles = tile_info(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)

    return GmmConfigs(
        dims=dims,
        tiles=tiles,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        out_dtype=resolved_out_dtype,
        acc_dtype=jnp.dtype(acc_dtype),
        zero_init=zero_initialize and unpermute_num_tokens is None,
        fuse_act=fuse_act,
        has_lhs_gather=has_lhs_gather,
        lhs_num_tokens=lhs_num_tokens,
        unpermute_num_tokens=unpermute_num_tokens,
    )


def get_metadata(cfgs: GmmConfigs) -> dict[str, str | int | float]:
    cfgs_dict = dataclasses.asdict(cfgs)
    ret = {}
    for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
        key = jax.tree_util.keystr(path, simple=True, separator=".")
        if not isinstance(val, str | int | float):
            val = str(val)
        ret[key] = val
    return ret


@jax.jit(
    static_argnames=[
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "maybe_quantize_lhs",
        "zero_initialize",
        "fuse_act",
        "rhs_quant_dtype",
        "unpermute_num_tokens",
        "bucket_base_override",
    ]
)
def gmm_v2(
    lhs: jax.Array,  # [size_m, size_k] or [num_tokens, size_k] with lhs_gather_indices
    rhs: jax.Array,  # [size_group, size_k, size_n]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    tile_info: TileSizes | TileFn = calculate_tiling,
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    rhs_global_scale: jax.Array | None = None,
    lhs_scale: jax.Array | None = None,  # [size_m or num_tokens, num_lhs_blocks]
    lhs_gather_indices: jax.Array | None = None,  # int32[size_m]
    unpermute_token_ids: jax.Array | None = None,  # int32[size_m]
    unpermute_weights: jax.Array | None = None,  # bf16/f32[size_m]
    unpermute_num_tokens: int | None = None,
    bucket_base_override: int | None = None,
) -> jax.Array:
    """GMM kernel implemented with emit_pipeline.

    Dynamically calculate offset lhs/out tiles to reduce redundant computations.
    Additionally, it adjusts dma size based on number of valid rows and utilize
    triple buffering on weights to better utilize memory.

    Optional fused routing modes:
        lhs_scale: Pre-quantized LHS block scales [rows, num_lhs_blocks] (skips
            inline BF16->FP8 quantization inside the kernel).
        lhs_gather_indices: 1-D int32[size_m] token ids; when set, ``lhs`` and
            ``lhs_scale`` are unpermuted [num_tokens, ...] tensors kept in VMEM
            and rows are gathered per expert tile inside the kernel.
        unpermute_token_ids / unpermute_weights / unpermute_num_tokens: When
            set, weighted expert outputs are accumulated directly into FP32
            VMEM per token owner and written once per N-tile to
            [unpermute_num_tokens, out_size_n].
        bucket_base_override: Optional override for partial-M bucket granularity
            (e.g. 32 for small-batch decode).
    """

    del precision

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    has_lhs_gather = lhs_gather_indices is not None
    has_unpermute = unpermute_num_tokens is not None

    if has_lhs_gather and lhs_scale is None:
        raise ValueError("lhs_gather_indices requires pre-quantized lhs_scale")
    if has_unpermute and (unpermute_token_ids is None or unpermute_weights is None):
        raise ValueError(
            "unpermute_num_tokens requires unpermute_token_ids and unpermute_weights"
        )

    out_dtype_hint = (
        jnp.dtype(preferred_element_type)
        if preferred_element_type is not None
        else (jnp.bfloat16.dtype if lhs_scale is not None else lhs.dtype)
    )
    size_m = (
        lhs_gather_indices.shape[0] if lhs_gather_indices is not None else lhs.shape[0]
    )
    sublane_dtype = out_dtype_hint if has_lhs_gather else lhs.dtype
    size_lhs_sublane = _get_lhs_sublane_size(sublane_dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)

    lhs_scale_num_blocks: int | None = None
    lhs_num_tokens = 0
    if has_lhs_gather:
        assert lhs_scale is not None
        assert lhs_gather_indices is not None
        lhs_scale_num_blocks = lhs_scale.shape[1]
        num_tokens_in = lhs.shape[0]
        padded_lhs_tokens = align_to(num_tokens_in, num_lanes)
        lhs_num_tokens = padded_lhs_tokens
        if padded_lhs_tokens != num_tokens_in:
            lhs = jnp.pad(lhs, ((0, padded_lhs_tokens - num_tokens_in), (0, 0)))
            lhs_scale = jnp.pad(
                lhs_scale, ((0, padded_lhs_tokens - num_tokens_in), (0, 0))
            )
        aligned_scale_cols = align_to(lhs_scale_num_blocks, num_lanes)
        if aligned_scale_cols != lhs_scale_num_blocks:
            lhs_scale = jnp.pad(
                lhs_scale, ((0, 0), (0, aligned_scale_cols - lhs_scale_num_blocks))
            )
        lhs_scale = lhs_scale.astype(jnp.bfloat16)
        if padded_size_m != size_m:
            lhs_gather_indices = jnp.pad(
                lhs_gather_indices, (0, padded_size_m - size_m), constant_values=-1
            )
        lhs_gather_ids_2d: jax.Array | None = jnp.broadcast_to(
            lhs_gather_indices.astype(jnp.int32)[:, None],
            (padded_size_m, num_lanes),
        )
    else:
        lhs_gather_ids_2d = None
        if padded_size_m != size_m:
            lhs = jnp.pad(lhs, ((0, padded_size_m - size_m), (0, 0)))
        if lhs_scale is not None:
            lhs_scale_num_blocks = lhs_scale.shape[1]
            if padded_size_m != size_m:
                lhs_scale = jnp.pad(lhs_scale, ((0, padded_size_m - size_m), (0, 0)))
            aligned_scale_cols = align_to(lhs_scale_num_blocks, num_lanes)
            if aligned_scale_cols != lhs_scale_num_blocks:
                lhs_scale = jnp.pad(
                    lhs_scale,
                    ((0, 0), (0, aligned_scale_cols - lhs_scale_num_blocks)),
                )
            lhs_scale = lhs_scale.astype(jnp.bfloat16)

    unperm_tok_2d: jax.Array | None = None
    unperm_wt_2d: jax.Array | None = None
    if has_unpermute:
        assert unpermute_token_ids is not None
        assert unpermute_weights is not None
        if padded_size_m != size_m:
            unpermute_token_ids = jnp.pad(
                unpermute_token_ids, (0, padded_size_m - size_m), constant_values=-1
            )
            unpermute_weights = jnp.pad(
                unpermute_weights, (0, padded_size_m - size_m), constant_values=0
            )
        unperm_tok_2d = jnp.broadcast_to(
            unpermute_token_ids.astype(jnp.int32)[:, None],
            (padded_size_m, num_lanes),
        )
        unperm_wt_2d = jnp.broadcast_to(
            unpermute_weights.astype(jnp.bfloat16)[:, None],
            (padded_size_m, num_lanes),
        )

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    else:
        if jnp.isscalar(group_offset):
            group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(tpu_info.vmem_capacity_bytes * 0.9)

    cfgs = make_gmm_configs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=preferred_element_type,
        acc_dtype=acc_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_global_scale=rhs_global_scale,
        lhs_scale_num_blocks=lhs_scale_num_blocks,
        routed_size_m=padded_size_m if has_lhs_gather else None,
        has_lhs_gather=has_lhs_gather,
        lhs_num_tokens=lhs_num_tokens,
        unpermute_num_tokens=unpermute_num_tokens,
        bucket_base_override=bucket_base_override,
    )
    dims = cfgs.dims
    tiles = cfgs.tiles

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = rhs_global_scale_spec = None
    if tiles.tile_m != tiles.bucket_base and pl.cdiv(dims.size_k, tiles.tile_k) > 1:
        raise NotImplementedError(
            f"Partial-M buckets (tile_m={tiles.tile_m}, bucket_base="
            f"{tiles.bucket_base}) need a single K step, but tile_k={tiles.tile_k} "
            f"splits size_k={dims.size_k}"
        )
    if has_lhs_gather and pl.cdiv(dims.size_k, tiles.tile_k) > 1:
        raise NotImplementedError(
            f"lhs_gather_indices requires a single K step, but tile_k={tiles.tile_k} "
            f"splits size_k={dims.size_k}"
        )
    if cfgs.rhs_cfgs.has_compact_scale and not compact_scale_tile_fits(
        tiles.tile_k, cast(int, cfgs.rhs_cfgs.quant_block_size), dims.size_k
    ):
        raise ValueError(
            f"Compact E4M3 scales need tile_k to cover all {dims.size_k} rows or a "
            f"multiple of {tpu_info.get_sublane_tiling(jnp.uint8)} "
            f"quant blocks; got tile_k={tiles.tile_k}, quant block size "
            f"{cfgs.rhs_cfgs.quant_block_size}"
        )
    if (
        cfgs.rhs_cfgs.has_compact_scale
        and not cfgs.rhs_cfgs.should_dequantize_before_matmul
    ):
        raise NotImplementedError(
            "Compact E4M3 scales need the weights dequantized before the matmul, "
            f"but quant block size {cfgs.rhs_cfgs.quant_block_size} is not below "
            f"the MXU column size {tpu_info.mxu_column_size}"
        )
    if rhs_global_scale is not None:
        global_shape = (dims.size_group, 1, dims.size_n)
        if (
            rhs_global_scale.dtype != jnp.float32
            or rhs_global_scale.shape != global_shape
        ):
            raise ValueError(
                f"rhs_global_scale must be FP32 {list(global_shape)}; got dtype "
                f"{rhs_global_scale.dtype}, shape {rhs_global_scale.shape}"
            )
        rhs_global_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_scale is not None:
        if not cfgs.rhs_cfgs.has_compact_scale:
            rhs_scale = rhs_scale.astype(jnp.float32)
        rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_bias is not None:
        rhs_bias = rhs_bias.astype(jnp.float32)
        rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    # Initialize scratch shapes.
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
    acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
    scratch_shapes: list[Any] = [
        # partial_out_ref
        pltpu.VMEM((dims.size_lhs_sublane, tiles.tile_n), cfgs.out_dtype),
        # acc_ref
        pltpu.VMEM((tiles.tile_m, acc_cols), cfgs.acc_dtype),
        # metadata_ref
        MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        ),
    ]

    if cfgs.zero_init:
        target_zero_ref_bytes = 2 * 1024 * 1024
        out_bytes = jnp.dtype(cfgs.out_dtype).itemsize
        tile_zero_m = target_zero_ref_bytes // num_lanes // out_bytes
        tile_zero_m = min(tile_zero_m, dims.size_m)

        scratch_shapes += [
            pltpu.VMEM((tile_zero_m, num_lanes), cfgs.out_dtype),
            pltpu.SemaphoreType.DMA((1,)),
        ]
    else:
        scratch_shapes += [None, None]

    if has_unpermute:
        assert unpermute_num_tokens is not None
        padded_unperm_tokens = align_to(unpermute_num_tokens, num_lanes)
        scratch_shapes += [
            pltpu.VMEM((padded_unperm_tokens, tiles.tile_n), jnp.float32),
            pltpu.VMEM((padded_unperm_tokens, tiles.tile_n), cfgs.out_dtype),
            pltpu.SemaphoreType.DMA((1,)),
        ]
        aligned_n = align_to(cfgs.out_size_n, tiles.tile_n)
        out_init = jax.ShapeDtypeStruct(
            (padded_unperm_tokens, aligned_n), cfgs.out_dtype
        )
    else:
        scratch_shapes += [None, None, None]
        aligned_n = align_to(cfgs.out_size_n, num_lanes)
        out_init = jax.ShapeDtypeStruct((dims.size_m, aligned_n), cfgs.out_dtype)

    rhs_weights = WeightsRef(
        weight=rhs, scale=rhs_scale, bias=rhs_bias, global_scale=rhs_global_scale
    )
    routing_refs = RoutingRefs(
        lhs_scale=lhs_scale,
        lhs_gather_ids=lhs_gather_ids_2d,
        unpermute_tok_ids=unperm_tok_2d,
        unpermute_weights=unperm_wt_2d,
    )
    routing_in_specs = RoutingRefs(
        lhs_scale=(
            pl.BlockSpec(memory_space=pltpu.VMEM if has_lhs_gather else pltpu.HBM)
            if lhs_scale is not None
            else None
        ),
        lhs_gather_ids=(
            pl.BlockSpec(memory_space=pltpu.HBM)
            if lhs_gather_ids_2d is not None
            else None
        ),
        unpermute_tok_ids=(
            pl.BlockSpec(memory_space=pltpu.HBM) if unperm_tok_2d is not None else None
        ),
        unpermute_weights=(
            pl.BlockSpec(memory_space=pltpu.HBM) if unperm_wt_2d is not None else None
        ),
    )

    out = pl.pallas_call(
        functools.partial(kernel_main, cfgs=cfgs),
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM if has_lhs_gather else pltpu.HBM),
                WeightsRef(
                    weight=pl.BlockSpec(memory_space=pltpu.HBM),
                    scale=rhs_scale_spec,
                    bias=rhs_bias_spec,
                    global_scale=rhs_global_scale_spec,
                ),
                routing_in_specs,
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=get_scope_name(cfgs),
        cost_estimate=get_cost_estimate(cfgs),
        metadata=get_metadata(cfgs),
    )(group_sizes, group_offset, lhs, rhs_weights, routing_refs)
    if has_unpermute:
        assert unpermute_num_tokens is not None
        return out[:unpermute_num_tokens, : cfgs.out_size_n]
    return out[:size_m, : cfgs.out_size_n]
