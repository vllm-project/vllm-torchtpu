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
# Provenance: model-owned copy of
# src/vllm_torchtpu/layers/adapter/custom_ops/gdn_attention_op.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   77eff5e0908cb1a06ad640223adbc3d87ffeeaa3).
#   Owned by models/qwen4_exp from this copy on.

import dataclasses
import functools
import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, cast

import jax
import jax.numpy as jnp
import torch
from einops import rearrange
from jax.sharding import PartitionSpec
from torch_tpu._internal import pallas
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from vllm_torchtpu.block_major_pool import (
    BlockMajorPoolBindable,
    BlockMajorPoolLayout,
    flat_manager_ids,
    kernel_view,
    unified_block_major_enabled,
)
from vllm_torchtpu.distributed.pcp import (
    get_or_create_pcp_mesh,
    get_pcp_rank,
    get_pcp_world_size,
)
from vllm_torchtpu.gdn_pool_layout import (
    unified_kv_layout_enabled_for_architecture,
)
from vllm_torchtpu.kernels.gdn.head_geometry import (
    GdnHeadGeometry,
    derive_gdn_head_geometry,
)
from vllm_torchtpu.layers.adapter.gdn_linear import (
    GdnColumnParallelLinear,
    GdnInterleavedColumnParallelLinear,
)
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.core.sequence_layout import (
    is_pcp_streaming_attention_metadata,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.utils import fresh_buffer, get_mesh_shape_product

from .. import envs
from ..gdn_attention import (
    gdn_step_metadata,
    run_jax_gdn_attention,
    run_jax_gdn_attention_pcp_tp_prefill,
    run_jax_gdn_attention_pooled,
    run_jax_gdn_attention_pooled_pcp_prefill_projection,
)
from ..kernels.gdn_v3 import wrapper as gdn_v3_wrapper
from ..kernels.gdn_v3.input_layout import (
    Conv1DInput,
    QKVColumns,
)
from ..mamba_tail_fold import prefill_checkpoint_of
from ..metadata_access import (
    mamba_ckpt_of,
    mamba_state_of,
)

# Set by the model plan through `configure` before the layers are built (the
# defaults are the small-batch / non-c48 choices).
_OPTIONS = {
    # One gdn_step_metadata op per step and cache group (plain unified pool).
    "GDN_HOIST_METADATA": False,
    # The pooled kernel reads a load-time float32 [kernel, 1, dim] conv weight.
    "GDN_CONV_WEIGHT_KMAJOR": False,
}


# VLLM_TPU_GDN_NORM_WEIGHT_F32: unset, "" or "0" off (default); "1" on;
# anything else raises. Not registered in envs.py: tpu_compiler keys it only
# when it is on, so the default leaves every compile key unchanged.
NORM_WEIGHT_F32_ENV = "VLLM_TPU_GDN_NORM_WEIGHT_F32"


def norm_weight_f32() -> bool:
    """VLLM_TPU_GDN_NORM_WEIGHT_F32: the gated output norm's weight is held in
    float32 from load."""
    return envs.env_strict_bool(NORM_WEIGHT_F32_ENV)()


def configure(**options) -> None:
    """Set `_OPTIONS` entries; unknown keys raise."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise KeyError(f"unknown gdn_attention_op options: {sorted(unknown)}")
    _OPTIONS.update(options)


_GDN_PCP_AXIS_NAME = "pcp"
_GDN_TP_AXIS_NAME = "tp"
_GDN_PCP_TP_STATE_AXIS = (_GDN_TP_AXIS_NAME, _GDN_PCP_AXIS_NAME)

if TYPE_CHECKING:

    class _GdnAttentionMetadata(Protocol):
        """The per-layer AttentionMetadata fields that GDN reads.

        The runner fills them with torch tensors, while AttentionMetadata
        annotates them as jax.Array.
        """

        block_tables: torch.Tensor
        seq_lens: torch.Tensor
        query_start_loc: torch.Tensor
        request_distribution: torch.Tensor
        mamba_state_indices: torch.Tensor | None


def _to_jax_ssm_state_dtype(dtype: torch.dtype) -> jnp.dtype:
    if dtype == torch.float32:
        return jnp.dtype(jnp.float32)
    if dtype == torch.bfloat16:
        return jnp.dtype(jnp.bfloat16)
    raise ValueError(
        f"Unsupported mamba_ssm_cache_dtype for TPU GDN: "
        f"{dtype}; expected float32 or bfloat16"
    )


def gdn_attention_core_tpu(
    mixed_qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    A_log: jax.Array,
    dt_bias: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    slot_read_offsets: jax.Array | None = None,
    *,
    mesh: jax.sharding.Mesh,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    num_spec_tokens: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    # Speculative decoding: vLLM's MambaSpec widens the conv state by
    # `num_spec` columns per slot. The extra columns are unused on TPU
    # (rollback keeps one full checkpoint per group slot instead of a
    # rolling window); only the first kernel_size - 1 columns hold data, so
    # slice them out for the kernel and write the result back into the same
    # (donated) buffer afterwards.
    state_len = conv_state.shape[1]
    if state_len > kernel_size - 1:
        conv_state_in = conv_state[:, : kernel_size - 1, :]
    else:
        conv_state_in = conv_state

    (new_conv_state, new_recurrent_state), output = run_jax_gdn_attention(
        mixed_qkv,
        b,
        a,
        conv_state_in,
        recurrent_state,
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
        slot_read_offsets,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        mesh=mesh,
        num_spec_tokens=num_spec_tokens,
    )
    if state_len > kernel_size - 1:
        # Write the kernel result into the first kernel_size - 1 columns of the
        # donated conv_state in place and leave the unused spec tail untouched.
        # A concat here would materialize a fresh full-width array that no
        # longer derives from the donated buffer, defeating the conv-cache
        # input_output_alias (a full-width alloc + copy per GDN layer per step);
        # the dynamic-update-slice keeps the write inside the donated buffer.
        new_conv_state = conv_state.at[:, : kernel_size - 1, :].set(new_conv_state)

    return new_conv_state, new_recurrent_state, output


def gdn_attention_pooled_core_tpu(
    mixed_qkv: jax.Array | Conv1DInput | QKVColumns,
    b: jax.Array,
    a: jax.Array | None,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    A_log: jax.Array,
    dt_bias: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    slot_read_offsets: jax.Array | None = None,
    ckpt_indices: jax.Array | None = None,
    stacked_state_indices: jax.Array | None = None,
    layer_row: jax.Array | None = None,
    *,
    mesh: jax.sharding.Mesh,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    recurrent_state_dtype: jnp.dtype,
    conv_state_dtype: jnp.dtype = jnp.bfloat16,
    num_spec_tokens: int = 0,
    conv_weight_kmajor: bool = False,
    step_metadata: tuple[jax.Array, ...] | None = None,
    prefill_ckpt: tuple[jax.Array, ...] | None = None,
    packed_metadata: jax.Array | None = None,
    metadata_only: bool = False,
    packed_size: int = 0,
    window_log: bool = False,
    window_factored: bool = False,
) -> tuple[jax.Array, jax.Array] | jax.Array:
    return run_jax_gdn_attention_pooled(
        mixed_qkv,
        b,
        a,
        recurrent_state,
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
        slot_read_offsets,
        ckpt_indices,
        stacked_state_indices,
        layer_row,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        recurrent_state_dtype=recurrent_state_dtype,
        conv_state_dtype=conv_state_dtype,
        mesh=mesh,
        num_spec_tokens=num_spec_tokens,
        conv_weight_kmajor=conv_weight_kmajor,
        step_metadata=step_metadata,
        prefill_ckpt=prefill_ckpt,
        packed_metadata=packed_metadata,
        metadata_only=metadata_only,
        packed_size=packed_size,
        window_log=window_log,
        window_factored=window_factored,
    )


def gdn_attention_core_tpu_pcp_prefill(
    mixed_qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    A_log: jax.Array,
    dt_bias: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pcp_size: int,
    interleave_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    state_len = conv_state.shape[1]
    if state_len > kernel_size - 1:
        conv_state_in = conv_state[:, : kernel_size - 1, :]
    else:
        conv_state_in = conv_state

    (new_conv_state, new_recurrent_state), output = (
        run_jax_gdn_attention_pcp_tp_prefill(
            mixed_qkv,
            b,
            a,
            conv_state_in,
            recurrent_state,
            conv_weight,
            conv_bias,
            A_log,
            dt_bias,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            mesh=mesh,
        )
    )
    if state_len > kernel_size - 1:
        new_conv_state = conv_state.at[:, : kernel_size - 1, :].set(new_conv_state)
    return new_conv_state, new_recurrent_state, output


def _get_pcp_size(vllm_config: VllmConfig) -> int:
    pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
    return pcp_size if pcp_size > 1 else 1


def _localize_gdn_mamba_spec_for_pcp(
    spec: MambaSpec,
    pcp_size: int,
    *,
    num_kq_heads: int,
    num_v_heads: int,
    d_k: int,
    d_v: int,
) -> MambaSpec:
    if pcp_size <= 1 or len(spec.shapes) != 2:
        return spec
    if is_conv_state_dim_first():
        raise NotImplementedError(
            "TPU GDN PCP state sharding requires VLLM_SSM_CONV_STATE_LAYOUT=SD."
        )

    conv_shape = tuple(spec.shapes[0])
    recurrent_shape = tuple(spec.shapes[1])
    if not conv_shape or not recurrent_shape:
        return spec

    geometry = derive_gdn_head_geometry(num_kq_heads, num_v_heads, pcp_size)
    expected_conv_dim = 2 * num_kq_heads * d_k + num_v_heads * d_v
    if conv_shape[-1] != expected_conv_dim:
        raise ValueError(
            "GDN MambaSpec conv width does not match its TP-local heads: "
            f"shape={conv_shape}, expected_width={expected_conv_dim}."
        )
    if recurrent_shape[0] != num_v_heads:
        raise ValueError(
            "GDN MambaSpec recurrent heads do not match its "
            f"TP-local V heads: shape={recurrent_shape}, "
            f"expected_heads={num_v_heads}."
        )

    unpadded_page_size = dataclasses.replace(
        spec, page_size_padded=None
    ).page_size_bytes
    page_size_padded = spec.page_size_padded
    if page_size_padded == unpadded_page_size:
        page_size_padded = None

    return dataclasses.replace(
        spec,
        shapes=geometry.local_state_shapes(spec.shapes, d_k, d_v),
        page_size_padded=page_size_padded,
    )


# GDN custom ops shared by every layer with the same kernel config. A
# JaxCallable caches its jax.export per instance, so one op per layer re-exported
# (and re-lowered) the identical kernel for every layer at every compile bucket.
_shared_gdn_ops: dict[tuple, Any] = {}
_shared_gdn_op_ids = itertools.count()


def _get_shared_gdn_op(kind: str, key: tuple, build: Callable[[str], Any]) -> Any:
    """Return the ``qwen4_exp::<kind>_<n>`` op for ``(kind, key)``, building it once.

    ``kind`` and ``key`` together must cover every value that the op's kernel
    and fake capture. ``build`` gets the ``<kind>_<n>`` part of the name and
    registers the op under ``qwen4_exp::``.
    """
    op = _shared_gdn_ops.get((kind, key))
    if op is None:
        op = build(f"{kind}_{next(_shared_gdn_op_ids)}")
        _shared_gdn_ops[(kind, key)] = op
    return op


def _gdn_step_metadata_jax(
    slot_read_offsets: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    distribution: jax.Array,
    ckpt_indices: jax.Array,
) -> tuple[jax.Array, ...]:
    return gdn_step_metadata(
        slot_read_offsets,
        state_indices,
        query_start_loc,
        seq_lens,
        distribution,
        ckpt_indices,
    )


def _gdn_step_metadata_op() -> Any:
    return _get_shared_gdn_op(
        "gdn_step_metadata",
        (),
        lambda name: pallas.jax_op(f"qwen4_exp::{name}", _gdn_step_metadata_jax),
    )


class GdnStepMetadataCache:
    """Per-forward memo of the pooled GDN step metadata (VLLM_TPU_GDN_HOIST_METADATA).

    The model creates one per forward and hands it to every GDN layer. Layers
    of one KV-cache group share one AttentionMetadata object, so the first of
    them computes `gdn_step_metadata` and the rest reuse it. Keyed on object
    identity (AttentionMetadata is an unhashable dataclass); a forward sees a
    handful of groups, so the scan is short.
    """

    def __init__(self) -> None:
        self._entries: list[tuple[str, Any, tuple[torch.Tensor, ...]]] = []

    def get(
        self,
        attn_metadata: Any,
        build: Callable[[], tuple[torch.Tensor, ...]],
        kind: str = "step",
    ) -> tuple[torch.Tensor, ...]:
        """``kind`` separates the memos of one group: ``"step"`` for
        VLLM_TPU_GDN_HOIST_METADATA, ``"kernel"`` for
        VLLM_TPU_GDN_STEP_KERNEL_METADATA."""
        for entry_kind, key, value in self._entries:
            if entry_kind == kind and key is attn_metadata:
                return value
        value = build()
        self._entries.append((kind, attn_metadata, value))
        return value


def _half_step(
    sp_half,
    attn_metadata,
    state_indices,
    distribution,
    slot_read_offsets,
    ckpt_offsets=None,
):
    """A GDN group's metadata for one token half of a micro-batched
    sequence-parallel step: ``(memo key, query_start_loc, seq_lens,
    distribution, slot_read_offsets)``. The memo key is the
    ``sequence_parallel.GdnHalf``.

    Requests continued from an earlier half read checkpoint 0, where that half
    wrote their final state: their entry of the per-block read offsets (indexed
    by the same state ids as the op's gather) becomes 0.

    ``ckpt_offsets``: the step's internal prefill checkpoint offsets
    (VLLM_TPU_MAMBA_TAIL_FOLD with VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN); the half
    then also carries its checkpoint offsets, state rows and prefix rows
    (``sequence_parallel.gdn_fold_halves``).
    """
    plan, g = sp_half
    half = plan.gdn(
        attn_metadata,
        attn_metadata.query_start_loc,
        attn_metadata.seq_lens,
        distribution,
        g,
        ckpt_offsets,
    )
    if half.resume_from_carry is not None and slot_read_offsets is not None:
        ids = state_indices.long()
        slot_read_offsets = slot_read_offsets.index_put(
            (ids,),
            torch.where(
                half.resume_from_carry,
                torch.zeros_like(slot_read_offsets[ids]),
                slot_read_offsets[ids],
            ),
        )
    return (
        half,
        half.query_start_loc,
        half.seq_lens,
        half.distribution,
        slot_read_offsets,
    )


def _lean_glue_enabled() -> bool:
    """Whether lean GDN glue is enabled (VLLM_TPU_GDN_LEAN_GLUE or
    VLLM_TPU_GDN_LEAN_GLUE3)."""
    return bool(envs.VLLM_TPU_GDN_LEAN_GLUE or envs.VLLM_TPU_GDN_LEAN_GLUE3)


# Prefixes of every GDN layer built with the pooled op, the rows of the stacks
# VLLM_TPU_GDN_LEAN_GLUE / VLLM_TPU_GDN_LEAN_GLUE3 passes to each layer.
_POOLED_GDN_PREFIXES: set[str] = set()


def stacked_gdn_prefixes(attn_metadata) -> list[str]:
    """The pooled GDN layers of this forward, in stack row order."""
    return sorted(p for p in _POOLED_GDN_PREFIXES if p in attn_metadata)


# Not registered with register_oot: the shared op serves every other model's
# QwenGatedDeltaNetAttention; this copy is built only by Qwen3.8-Flash, which
# constructs its subclass (gdn.Qwen4ExpGatedDeltaNetAttention) directly.
class VllmGatedDeltaNetAttention(QwenGatedDeltaNetAttention, BlockMajorPoolBindable):
    # Whether pooled ops consume the merged block-major unified pool, along
    # with `(pool_index, layout)` once bound by `set_block_major_pool()`.
    # Class-level defaults support test/mock instances constructed without `__init__`.
    _bm_kernel: bool = False
    _pooled_conv_state_dtype: torch.dtype = torch.bfloat16
    _bm_region: tuple[int, BlockMajorPoolLayout] | None = None
    pooled_qkvz_input: bool = False
    # Whether this layer's pooled state may run the GDN window log
    # (VLLM_TPU_GDN_WINDOW_LOG); the model's config validation admits it.
    window_log_supported: bool = False
    _pooled_pass_qkvz: bool = False
    gdn_pooled_stacked_op: Callable[..., torch.Tensor] | None = None

    # Narrowed to the layer that _create_conv1d installs.
    # pyrefly: ignore[bad-override-mutable-attribute]
    conv1d: GdnColumnParallelLinear

    def __init__(
        self,
        *args,
        pooled_conv_state_dtype: torch.dtype = torch.bfloat16,
        **kwargs,
    ):
        _to_jax_ssm_state_dtype(pooled_conv_state_dtype)
        self._pooled_conv_state_dtype = pooled_conv_state_dtype
        super().__init__(*args, **kwargs)
        self._create_conv1d()
        pcp_enabled = self._pcp_streaming_enabled()
        self._pcp_streaming_configured = pcp_enabled
        # `_require_pcp_projection_parameters` hands this weight straight to
        # `fused_qkvz_projection_pcp_gdn`, which validates it as [n_out, n_in].
        if hasattr(self, "in_proj_qkvz") and (
            pcp_enabled or not envs.VLLM_TPU_C128_ROW53_FAST
        ):
            setattr(self.in_proj_qkvz, KEEP_VLLM_LAYOUT_ATTR, True)
        # Bound by the runner during KV-cache initialization; None until then
        # (warmup/profiling runs check this).
        # vLLM's MambaBase types kv_cache as tuple[Tensor, ...].
        # pyrefly: ignore[bad-assignment]
        self.kv_cache = None
        # The wrapper context types vllm_config as object.
        vllm_context = get_vllm_model_wrapper_context()
        vllm_config = cast(VllmConfig | None, vllm_context.vllm_config)
        mesh_tp1 = (
            vllm_context.mesh is not None
            and get_mesh_shape_product(vllm_context.mesh, "model") == 1
        )
        self._bm_kernel = vllm_config is not None and unified_block_major_enabled(
            vllm_config
        )
        self._pooled_pass_qkvz = bool(
            envs.VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ
            and type(self).pooled_qkvz_input
            and (self.tp_size == 1 or (envs.VLLM_TPU_C128_ROW53_FAST and mesh_tp1))
            and hasattr(self, "in_proj_qkvz")
        )
        self.gdn_op = self._build_gdn_op()
        self.gdn_pooled_op = self._build_pooled_gdn_op(block_major=self._bm_kernel)
        _POOLED_GDN_PREFIXES.add(self.prefix)
        self.gdn_pooled_stacked_op = (
            self._build_pooled_gdn_op(stacked=True)
            if _lean_glue_enabled() and not self._bm_kernel
            else None
        )
        self._pooled_pack_ba = bool(
            envs.VLLM_TPU_C128_ROW53_FAST
            and self.gdn_pooled_stacked_op is not None
            and mesh_tp1
            and hasattr(self, "in_proj_qkvz")
        )
        self.gdn_pooled_stacked_pack_ba_op = (
            self._build_pooled_gdn_op(stacked=True, pack_ba=True)
            if self._pooled_pack_ba
            else None
        )
        # VLLM_TPU_MAMBA_TAIL_FOLD: used on steps whose metadata carries
        # internal prefill checkpoints (mamba_tail_fold.py).
        self.gdn_pooled_ckpt_op = (
            self._build_pooled_gdn_op(block_major=self._bm_kernel, prefill_ckpt=True)
            if envs.VLLM_TPU_MAMBA_TAIL_FOLD
            else None
        )
        # VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN: the token halves of a
        # micro-batched sequence-parallel step under the fold.
        self.gdn_pooled_ckpt_rows_op = (
            self._build_pooled_gdn_op(
                block_major=self._bm_kernel,
                prefill_ckpt=True,
                prefill_state_rows=True,
            )
            if envs.VLLM_TPU_MAMBA_TAIL_FOLD and envs.VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN
            else None
        )
        # Block-major state ids are per layer (pool_index), so only the
        # plain unified pool can share one step's metadata across layers.
        self.gdn_pooled_hoisted_op = (
            self._build_pooled_gdn_op(hoisted=True)
            if _OPTIONS["GDN_HOIST_METADATA"] and not self._bm_kernel
            else None
        )
        # VLLM_TPU_GDN_STEP_KERNEL_METADATA: the step op building the packed
        # kernel metadata and the layer op consuming it. Plain unified pool
        # only, as for the hoisted op.
        step_kmeta = envs.VLLM_TPU_GDN_STEP_KERNEL_METADATA and not self._bm_kernel
        self.gdn_kernel_metadata_op = (
            self._build_pooled_gdn_op(kernel_metadata="step") if step_kmeta else None
        )
        self.gdn_pooled_kmeta_op = (
            self._build_pooled_gdn_op(kernel_metadata="layer") if step_kmeta else None
        )
        # Built here, not on first use: registering a custom op while dynamo
        # traces the forward is an error.
        self.gdn_step_metadata_op = (
            _gdn_step_metadata_op() if self.gdn_pooled_hoisted_op is not None else None
        )
        self.gdn_pcp_op = (
            self._build_gdn_op(pcp_streaming=True) if pcp_enabled else None
        )
        self.gdn_pooled_pcp_op = (
            self._build_pooled_pcp_gdn_op(block_major=self._bm_kernel)
            if pcp_enabled
            else None
        )

    def set_block_major_pool(
        self, pool_index: int, layout: BlockMajorPoolLayout
    ) -> None:
        """Binds this layer to its region index within the merged block-major pool."""
        assert self._bm_kernel, "pooled ops were built for per-region pools"
        self._bm_region = (pool_index, layout)

    def _bm_state_ids(self, ids: torch.Tensor) -> torch.Tensor:
        if not self._bm_kernel:
            return ids
        assert self._bm_region is not None
        pool_index, layout = self._bm_region
        return flat_manager_ids(ids, pool_index, layout.num_pools)

    def _stacked_slot_rows(
        self, state_indices: torch.Tensor, slot_read_offsets: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Every pooled GDN layer's state indices of the step, stacked
        [layers, max_reqs], and this layer's row (VLLM_TPU_GDN_LEAN_GLUE).

        Each layer builds the same stack from the forward context, so the
        read-offset gather, the PER_SEQ roll and the kernels' SMEM operands
        are one computation a step (XLA merges the identical ops) and each
        kernel reads its row. (None, None) when the flag is off, without
        speculative decoding, or with the block-major pool, whose per-layer
        id mapping the stack does not apply.
        """
        if not _lean_glue_enabled() or slot_read_offsets is None or self._bm_kernel:
            return None, None
        attn_metadata = get_forward_context().attn_metadata
        prefixes = stacked_gdn_prefixes(attn_metadata)
        if self.prefix not in prefixes:
            return None, None
        rows = []
        for p in prefixes:
            md_state = mamba_state_of(attn_metadata[p])
            assert md_state is not None
            rows.append(md_state.to(torch.int32))
        stacked = torch.stack(rows)
        if stacked.shape[-1] != state_indices.shape[0]:
            raise RuntimeError(
                f"GDN layers disagree on the request count: {tuple(stacked.shape)} "
                f"vs {tuple(state_indices.shape)}"
            )
        row = torch.full(
            (1,), prefixes.index(self.prefix), dtype=torch.int32, device=stacked.device
        )
        return stacked, row

    @property
    def tp_head_geometry(self) -> GdnHeadGeometry:
        return derive_gdn_head_geometry(
            self.num_k_heads, self.num_v_heads, self.tp_size
        )

    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        if self.gqa_interleaved_layout:
            group_v = self.num_v_heads // self.num_k_heads * self.head_v_dim
            return GdnInterleavedColumnParallelLinear(
                input_size=hidden_size,
                geometry=self.tp_head_geometry,
                group_sizes=[self.head_k_dim, self.head_k_dim, group_v, group_v],
                replicated_segments=[True, True, False, False],
                quant_config=quant_config,
                prefix=prefix,
            )
        return GdnColumnParallelLinear(
            input_size=hidden_size,
            geometry=self.tp_head_geometry,
            d_k=self.head_k_dim,
            d_v=self.head_v_dim,
            include_z=True,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        if self.gqa_interleaved_layout:
            group_v = num_v_heads // self.num_k_heads
            return GdnInterleavedColumnParallelLinear(
                input_size=hidden_size,
                geometry=self.tp_head_geometry,
                group_sizes=[group_v, group_v],
                replicated_segments=[False, False],
                quant_config=quant_config,
                prefix=prefix,
            )
        return super().create_ba_proj(hidden_size, num_v_heads, quant_config, prefix)

    def _create_conv1d(self) -> None:
        # Upstream constructs conv1d directly and installs its Mamba loader
        # after create_qkvz_proj. Replace it before checkpoint loading, using
        # the same Q/K/V partitioning as the input projection.
        self.conv1d = GdnColumnParallelLinear(
            input_size=self.conv_kernel_size,
            geometry=self.tp_head_geometry,
            d_k=self.head_k_dim,
            d_v=self.head_v_dim,
            include_z=False,
            params_dtype=self.conv1d.weight.dtype,
            prefix=f"{self.prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        if spec is None:
            return None
        assert isinstance(spec, MambaSpec)
        return _localize_gdn_mamba_spec_for_pcp(
            spec,
            _get_pcp_size(vllm_config),
            num_kq_heads=self.tp_head_geometry.local_num_kq_heads,
            num_v_heads=self.tp_head_geometry.local_num_v_heads,
            d_k=self.head_k_dim,
            d_v=self.head_v_dim,
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        conv_state_dtype, temporal_state_dtype = super().get_state_dtype()
        if unified_kv_layout_enabled_for_architecture(self.model_config.architecture):
            # Declare exactly what the pool physically stores. vLLM sizes the
            # mamba page from the dtype declared HERE and asserts the padded
            # page covers it, while the block-slot derivation budgets the page
            # from the same explicit conv state dtype. Declaring anything
            # wider is not conservative, it is a contradiction: the two
            # disagreed once and every hybrid GDN engine failed to start on
            # that assert.
            conv_state_dtype = self._pooled_conv_state_dtype
        else:
            # TODO: Support bf16 conv state.
            # Per-layer cache: unlike the pool, the declared dtype IS the
            # storage dtype (vLLM strides the raw tensor with it), and this
            # kernel path still reads fp32 conv state. Nothing pads this
            # layout, so the wider declaration costs only its own bytes.
            conv_state_dtype = torch.float32
        return conv_state_dtype, temporal_state_dtype

    def _pooled_conv_weight(self) -> torch.Tensor:
        """The conv weight in the layout the pooled GDN op was built for."""
        if _OPTIONS["GDN_CONV_WEIGHT_KMAJOR"]:
            w = self.conv_weight_kmajor
            assert isinstance(w, torch.Tensor)
            return w
        return self.conv1d.weight

    def process_weights_after_loading(
        self, act_dtype: torch.dtype | None = None
    ) -> None:
        """Back the conv weight with a buffer of its own 3-D shape.

        The upstream layer rebinds `conv1d.weight` to an `unsqueeze(1)` view
        of the 2-D ColumnParallelLinear buffer and the sharded loader fills it
        through row slices, so the device buffer behind the Parameter stays
        2-D. torch_tpu hands a compiled executable the buffer behind each
        argument and re-materializes a shape-mismatched argument as a
        standalone `tt_jit_as_strided` program before every forward. One
        `fresh_buffer` copy at load time removes that per-step program.
        """
        del act_dtype
        w = self.conv1d.weight
        self.conv1d.weight.data = fresh_buffer(w)
        if _OPTIONS["GDN_CONV_WEIGHT_KMAJOR"]:
            # The pooled kernel's float32 [kernel_size, 1, dim] weight, so the
            # swap and cast run once here instead of in every forward. The
            # other GDN paths keep reading `conv1d.weight`.
            self.register_buffer(
                "conv_weight_kmajor",
                fresh_buffer(w.detach().permute(2, 1, 0).to(torch.float32)),
                persistent=False,
            )
        if norm_weight_f32():
            # RMSNormGated.forward_static runs `weight.float()` on every call;
            # on a float32 weight that is the identity, so the per-layer cast
            # leaves the program. The bf16 -> f32 conversion is exact, and the
            # norm's output keeps the input's dtype.
            self.norm.weight.data = fresh_buffer(
                self.norm.weight.detach().to(torch.float32)
            )

    # pyrefly: ignore[bad-override]
    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        geometry = self.tp_head_geometry
        conv_state_shape, temporal_state_shape = geometry.local_state_shapes(
            super().get_state_shape(),
            self.head_k_dim,
            self.head_v_dim,
            conv_dim_axis=0 if is_conv_state_dim_first() else -1,
        )
        conv_state_shape = conv_state_shape[:-1] + (1, conv_state_shape[-1])
        return conv_state_shape, temporal_state_shape

    @staticmethod
    def _pcp_streaming_enabled() -> bool:
        vllm_context = get_vllm_model_wrapper_context()
        if vllm_context.vllm_config is None:
            return False
        parallel_config = cast(VllmConfig, vllm_context.vllm_config).parallel_config
        return parallel_config.prefill_context_parallel_size > 1

    def _build_gdn_op(self, *, pcp_streaming: bool = False):
        local_num_v_heads = self.num_v_heads // self.tp_size
        local_num_kq_heads = self.tp_head_geometry.local_num_kq_heads
        has_conv_bias = self.conv1d.bias is not None
        vllm_context = get_vllm_model_wrapper_context()
        # The non-PCP op uses num_spec_tokens for verify/rollback. PCP is a
        # prefill-only path admitted at the platform boundary; its widened
        # conv-state tail is preserved by gdn_attention_core_tpu_pcp_prefill.
        num_spec_tokens = self.num_spec

        def _fake_gdn(mixed_qkv, _b, _a, conv_state, recurrent_state, *args, **kwargs):
            num_tokens = mixed_qkv.size(0)
            out_shape = (num_tokens, local_num_v_heads, self.head_v_dim)
            return (
                torch.empty_like(conv_state),
                torch.empty_like(recurrent_state),
                torch.empty(out_shape, dtype=mixed_qkv.dtype, device=mixed_qkv.device),
            )

        if pcp_streaming:
            parallel_config = cast(VllmConfig, vllm_context.vllm_config).parallel_config
            interleave_size = parallel_config.cp_kv_cache_interleave_size
            if not isinstance(interleave_size, int) or interleave_size <= 0:
                raise ValueError(
                    "GDN PCP streaming requires cp_kv_cache_interleave_size > 0."
                )
            pcp_mesh = get_or_create_pcp_mesh(
                axis_name=_GDN_PCP_AXIS_NAME,
                tp_axis_name=_GDN_TP_AXIS_NAME,
            )
            pcp_size = get_pcp_world_size()
            if pcp_size != pcp_mesh.shape[_GDN_PCP_AXIS_NAME]:
                raise ValueError(
                    f"PCP world size {pcp_size} does not match mesh shape "
                    f"{pcp_mesh.shape[_GDN_PCP_AXIS_NAME]}."
                )
            if self.tp_size != pcp_mesh.shape[_GDN_TP_AXIS_NAME]:
                raise ValueError(
                    f"TP size {self.tp_size} does not match mesh shape "
                    f"{pcp_mesh.shape[_GDN_TP_AXIS_NAME]}."
                )
            derive_gdn_head_geometry(local_num_kq_heads, local_num_v_heads, pcp_size)
            op_name = f"qwen4_exp::gdn_attention_pcp_{self.prefix.replace('.', '_')}"
            wrapped_fn = functools.partial(
                gdn_attention_core_tpu_pcp_prefill,
                mesh=pcp_mesh,
                n_kq=local_num_kq_heads,
                n_v=local_num_v_heads,
                d_k=self.head_k_dim,
                d_v=self.head_v_dim,
                kernel_size=self.conv_kernel_size,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
            )
            input_partition_specs = (
                PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME),  # mixed_qkv
                PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME),  # b
                PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME),  # a
                PartitionSpec(None, None, _GDN_PCP_TP_STATE_AXIS),  # conv_state
                PartitionSpec(
                    None, _GDN_PCP_TP_STATE_AXIS, None, None
                ),  # recurrent_state
                PartitionSpec(_GDN_TP_AXIS_NAME),  # conv_weight
                (
                    PartitionSpec(_GDN_TP_AXIS_NAME) if has_conv_bias else None
                ),  # conv_bias
                PartitionSpec(_GDN_TP_AXIS_NAME),  # A_log
                PartitionSpec(_GDN_TP_AXIS_NAME),  # dt_bias
                PartitionSpec(),  # state_indices
                PartitionSpec(),  # query_start_loc
                PartitionSpec(),  # request_distribution
                PartitionSpec(),  # seq_lens
            )
            output_partition_specs = (
                PartitionSpec(None, None, _GDN_PCP_TP_STATE_AXIS),  # new_conv_state
                PartitionSpec(
                    None, _GDN_PCP_TP_STATE_AXIS, None, None
                ),  # new_recurrent_state
                PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME, None),  # output
            )
            # Torchtpu native jax_op. The pcp_streaming wrapper adds only
            # kernel_reload's dispatcher, which GDN does not use.
            # pyrefly: ignore[no-matching-overload]
            gdn_jax_op = pallas.jax_op(
                op_name,
                wrapped_fn,
                donate_argnums=(3, 4),
                mesh=pcp_mesh,
                input_partition_specs=input_partition_specs,
                output_partition_specs=output_partition_specs,
            )
        else:
            op_name = f"qwen4_exp::gdn_attention_{self.prefix.replace('.', '_')}"
            wrapped_fn = functools.partial(
                gdn_attention_core_tpu,
                mesh=vllm_context.mesh,
                n_kq=local_num_kq_heads,
                n_v=local_num_v_heads,
                d_k=self.head_k_dim,
                d_v=self.head_v_dim,
                kernel_size=self.conv_kernel_size,
                num_spec_tokens=num_spec_tokens,
            )
            gdn_jax_op = pallas.jax_op(op_name, wrapped_fn, donate_argnums=(3, 4))

        gdn_jax_op.register_fake(_fake_gdn)

        def gdn_impl(
            mixed_qkv: torch.Tensor,
            b: torch.Tensor,
            a: torch.Tensor,
            conv_state: torch.Tensor,
            recurrent_state: torch.Tensor,
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            state_indices: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
            seq_lens: torch.Tensor,
            slot_read_offsets: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # The PCP prefill op keeps its original 13-arg signature. Its
            # speculative state tail is not a rollback operand.
            extra_args = () if pcp_streaming else (slot_read_offsets,)
            new_conv, new_rec, outputs = gdn_jax_op(
                mixed_qkv,
                b,
                a,
                conv_state,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                request_distribution,
                seq_lens,
                *extra_args,
            )

            conv_state.copy_(new_conv)
            recurrent_state.copy_(new_rec)

            return outputs

        return gdn_impl

    def _prepare_pooled_gdn_input(
        self,
        mixed_qkv: jax.Array,
        seq_lens: jax.Array,
        mesh: jax.sharding.Mesh,
    ) -> jax.Array | Conv1DInput | QKVColumns:
        """Keep the ordinary projection input unchanged."""
        return mixed_qkv

    def _build_pooled_gdn_op(
        self,
        *,
        block_major: bool = False,
        hoisted: bool = False,
        prefill_ckpt: bool = False,
        prefill_state_rows: bool = False,
        kernel_metadata: str | None = None,
        stacked: bool = False,
        pack_ba: bool = False,
    ):
        """The pooled GDN op. ``prefill_ckpt``: the variant taking internal
        prefill checkpoint offsets and blocks (VLLM_TPU_MAMBA_TAIL_FOLD);
        ``prefill_state_rows`` also takes each sequence's state rows, for
        micro-batched sequence-parallel halves
        (VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN, ``fused_conv1d_gdn``).
        ``kernel_metadata`` (VLLM_TPU_GDN_STEP_KERNEL_METADATA): ``"step"``
        builds the op returning the step's packed kernel metadata;
        ``"layer"`` the layer op taking it as a last operand.
        ``stacked`` (VLLM_TPU_GDN_LEAN_GLUE): takes the step's stacked GDN
        layer state indices and this layer's row index."""
        vllm_context = get_vllm_model_wrapper_context()
        local_num_v_heads = self.num_v_heads // self.tp_size
        vllm_config = cast(VllmConfig, vllm_context.vllm_config)
        mesh = vllm_context.mesh
        n_kq = self.tp_head_geometry.local_num_kq_heads
        d_k = self.head_k_dim
        d_v = self.head_v_dim
        kernel_size = self.conv_kernel_size
        recurrent_state_dtype = _to_jax_ssm_state_dtype(self.get_state_dtype()[1])
        conv_state_dtype = _to_jax_ssm_state_dtype(self._pooled_conv_state_dtype)
        # Speculative decoding: verify windows run in the GDN kernel's SPEC
        # mode with one state checkpoint per window position kept inside
        # the request's state block; rejected drafts are rolled back by
        # checkpoint selection (see TPUModelRunner.mamba_slot_read_offsets).
        num_spec_tokens = self.num_spec
        conv_weight_kmajor = _OPTIONS["GDN_CONV_WEIGHT_KMAJOR"]
        # The window log replaces checkpoints 1..K with the draft operands
        # in checkpoint block 0; every pooled call of the engine runs it.
        window_log = bool(envs.VLLM_TPU_GDN_WINDOW_LOG)
        window_factored = bool(envs.VLLM_TPU_GDN_WINDOW_FACTORED)
        if window_factored and not window_log:
            raise ValueError(
                "VLLM_TPU_GDN_WINDOW_FACTORED refused: it needs VLLM_TPU_GDN_WINDOW_LOG"
            )
        if window_log and (not type(self).window_log_supported or num_spec_tokens < 1):
            raise ValueError(
                f"VLLM_TPU_GDN_WINDOW_LOG refused: {type(self).__name__} with "
                f"{num_spec_tokens} speculative tokens does not run the GDN "
                "window log"
            )
        # VLLM_TPU_GDN_STEP_KERNEL_METADATA: the step op's output length, from
        # the scheduler's static limits only (the token dim is dynamic in the
        # traced forward; no shape of it may reach a Python int).
        packed_size = 0
        if kernel_metadata is not None:
            scheduler = getattr(vllm_config, "scheduler_config", None)
            max_tokens = getattr(scheduler, "max_num_batched_tokens", None) or 16384
            max_seqs = getattr(scheduler, "max_num_seqs", None) or 256
            packed_size = gdn_v3_wrapper.packed_kernel_metadata_size(
                max_tokens, max_seqs, num_spec_tokens
            )

        # Written out rather than functools.partial so pool_block_tokens is
        # read per call instead of at build time; pallas.jax_op requires a
        # fully annotated signature, so the operands are spelled out.
        def run(
            mixed_qkv,
            b,
            a,
            recurrent_state,
            conv_weight,
            conv_bias,
            A_log,
            dt_bias,
            state_indices,
            query_start_loc,
            distribution,
            seq_lens,
            slot_read_offsets,
            ckpt_indices,
            step_metadata=None,
            prefill_ckpt=None,
            packed_metadata=None,
            metadata_only=False,
            stacked_state_indices=None,
            layer_row=None,
        ):
            # Fold the `(num_blocks, rows_per_block, *page)` block-major pool so
            # pool adapters index flat kernel blocks along dim 0; both reshapes
            # compile to zero-copy bitcasts on the donated buffer.
            pool = kernel_view(recurrent_state) if block_major else recurrent_state
            prepared_qkv = self._prepare_pooled_gdn_input(mixed_qkv, seq_lens, mesh)
            result = gdn_attention_pooled_core_tpu(
                prepared_qkv,
                b,
                a,
                pool,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                stacked_state_indices,
                layer_row,
                mesh=mesh,
                n_kq=n_kq,
                n_v=local_num_v_heads,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                # Manager block size: the pool may be born at a smaller
                # kernel granularity for backends with a fixed kernel
                # block. Read lazily at first call: the executor finalizes
                # cache_config.block_size only AFTER load_model, and hybrid
                # models construct GDN layers before the first
                # full-attention layer would ever see the adjusted value.
                pool_block_tokens=vllm_config.cache_config.block_size,
                recurrent_state_dtype=recurrent_state_dtype,
                conv_state_dtype=conv_state_dtype,
                num_spec_tokens=num_spec_tokens,
                conv_weight_kmajor=conv_weight_kmajor,
                step_metadata=step_metadata,
                prefill_ckpt=prefill_ckpt,
                packed_metadata=packed_metadata,
                metadata_only=metadata_only,
                packed_size=packed_size if metadata_only else 0,
                window_log=window_log,
                window_factored=window_factored,
            )
            if not block_major or metadata_only:
                return result
            new_pool, output = result
            return new_pool.reshape(recurrent_state.shape), output

        def wrapped_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None = None,
            ckpt_indices: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
            )

        # VLLM_TPU_GDN_HOIST_METADATA: the step's `gdn_step_metadata` outputs
        # replace the slot read-offset buffer and the checkpoint ids.
        def wrapped_hoisted_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            read_offsets: jax.Array,
            ckpt_indices: jax.Array,
            ps_query_start_loc: jax.Array,
            ps_seq_lens: jax.Array,
            ps_state_indices: jax.Array,
            ps_read_offsets: jax.Array,
            ps_ckpt_indices: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                None,
                None,
                step_metadata=(
                    read_offsets,
                    ckpt_indices,
                    ps_query_start_loc,
                    ps_seq_lens,
                    ps_state_indices,
                    ps_read_offsets,
                    ps_ckpt_indices,
                ),
            )

        def wrapped_ckpt_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None,
            ckpt_indices: jax.Array | None,
            ckpt_offsets: jax.Array,
            ckpt_blocks: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                prefill_ckpt=(ckpt_offsets, ckpt_blocks),
            )

        def wrapped_ckpt_rows_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None,
            ckpt_indices: jax.Array | None,
            ckpt_offsets: jax.Array,
            ckpt_blocks: jax.Array,
            state_rows: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                prefill_ckpt=(ckpt_offsets, ckpt_blocks, state_rows),
            )

        def wrapped_kmeta_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None,
            ckpt_indices: jax.Array | None,
            packed_metadata: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                packed_metadata=packed_metadata,
            )

        def step_kmeta_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None = None,
            ckpt_indices: jax.Array | None = None,
        ) -> jax.Array:
            # Reads only shapes of the activations and the pool.
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                metadata_only=True,
            )

        def _fake_step_kmeta(mixed_qkv, *args):
            # Static length: reading the (dynamic) token dim here would
            # specialize the traced forward on it.
            return torch.empty(
                (packed_size,), dtype=torch.int32, device=mixed_qkv.device
            )

        def _fake_gdn(mixed_qkv, _b, _a, recurrent_state, *args, **kwargs):
            num_tokens = mixed_qkv.size(0)
            out_shape = (num_tokens, local_num_v_heads, d_v)
            out = torch.empty(out_shape, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
            return torch.empty_like(recurrent_state), out

        def _fake_gdn_pack_ba(mixed_qkv, _ba, recurrent_state, *args, **kwargs):
            num_tokens = mixed_qkv.size(0)
            out_shape = (num_tokens, local_num_v_heads, d_v)
            out = torch.empty(out_shape, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
            return torch.empty_like(recurrent_state), out

        def build_step_kmeta_op(op_name: str):
            op = pallas.jax_op(f"qwen4_exp::{op_name}", step_kmeta_fn)
            op.register_fake(_fake_step_kmeta)
            return op

        def wrapped_stacked_fn(
            mixed_qkv: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None,
            ckpt_indices: jax.Array | None,
            stacked_state_indices: jax.Array,
            layer_row: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                stacked_state_indices=stacked_state_indices,
                layer_row=layer_row,
            )

        def wrapped_stacked_pack_ba_fn(
            mixed_qkv: jax.Array,
            ba: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None,
            ckpt_indices: jax.Array | None,
            stacked_state_indices: jax.Array,
            layer_row: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(
                mixed_qkv,
                ba,
                None,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                stacked_state_indices=stacked_state_indices,
                layer_row=layer_row,
            )

        if pack_ba:
            assert stacked and not block_major and not prefill_ckpt and not hoisted

        def build_op(op_name: str):
            # The recurrent state (arg 3, or arg 2 when pack_ba omits `a` so
            # no None-able operand precedes the donated pool across pallas.jax_op)
            # is the attention-shaped pool: the ssm and conv byte-regions are
            # read/written through it by the pool adapters, so it is the only
            # donated input.
            op = pallas.jax_op(
                f"qwen4_exp::{op_name}",
                wrapped_stacked_pack_ba_fn
                if pack_ba
                else wrapped_hoisted_fn
                if hoisted
                else wrapped_ckpt_rows_fn
                if prefill_state_rows
                else wrapped_ckpt_fn
                if prefill_ckpt
                else wrapped_kmeta_fn
                if kernel_metadata == "layer"
                else wrapped_stacked_fn
                if stacked
                else wrapped_fn,
                donate_argnums=(2,) if pack_ba else (3,),
            )
            op.register_fake(_fake_gdn_pack_ba if pack_ba else _fake_gdn)
            return op

        if kernel_metadata is not None:
            assert not block_major and not prefill_ckpt and not hoisted and not stacked
            kind = (
                "gdn_kernel_metadata"
                if kernel_metadata == "step"
                else "gdn_attention_pooled_kmeta"
            )
        elif hoisted:
            assert not block_major and not prefill_ckpt and not stacked
            kind = "gdn_attention_pooled_hoisted"
        elif stacked:
            assert not block_major and not prefill_ckpt
            kind = (
                "gdn_attention_pooled_stacked_pack_ba"
                if pack_ba
                else "gdn_attention_pooled_stacked"
            )
        else:
            kind = "gdn_attention_pooled_bm" if block_major else "gdn_attention_pooled"
            if prefill_ckpt:
                kind += "_ckpt"
            if prefill_state_rows:
                assert prefill_ckpt
                kind += "_rows"
        gdn_jax_op = _get_shared_gdn_op(
            kind,
            (
                type(self)._prepare_pooled_gdn_input,
                id(mesh),
                id(vllm_config),
                n_kq,
                local_num_v_heads,
                d_k,
                d_v,
                kernel_size,
                recurrent_state_dtype,
                conv_state_dtype,
                num_spec_tokens,
                conv_weight_kmajor,
                window_log,
                window_factored,
                _lean_glue_enabled(),
                bool(envs.VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT),
                bool(envs.VLLM_TPU_GDN_DIRECT_SOLVE),
                bool(envs.VLLM_TPU_GDN_G1_BODY),
                bool(envs.VLLM_TPU_GDN_LOG_TILE8_G1),
                bool(envs.VLLM_TPU_GDN_G1_FAST_VMEM),
                bool(envs.VLLM_TPU_GDN_PACK_KB3_DMA),
                bool(envs.VLLM_TPU_GDN_SCATTER_FREE_META),
                bool(envs.VLLM_TPU_GDN_V3_SINGLE_LAUNCH),
                bool(envs.VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ),
                bool(
                    envs.VLLM_TPU_GDN_WINDOW_TILE or envs.VLLM_TPU_GDN_V3_WINDOW_VERIFY
                ),
                bool(envs.VLLM_TPU_GDN_PREFILL_BF16_QKV_2D),
                bool(getattr(self, "_pooled_pass_qkvz", False)),
                bool(envs.VLLM_TPU_C128_ROW53_FAST),
            ),
            build_step_kmeta_op if kernel_metadata == "step" else build_op,
        )

        if kernel_metadata == "step":

            def kmeta_impl(*inputs: torch.Tensor) -> torch.Tensor:
                return gdn_jax_op(*inputs)

            return kmeta_impl

        if pack_ba:

            def gdn_pack_ba_impl(
                mixed_qkv: torch.Tensor,
                ba: torch.Tensor,
                recurrent_state: torch.Tensor,
                conv_weight: torch.Tensor,
                conv_bias: torch.Tensor | None,
                A_log: torch.Tensor,
                dt_bias: torch.Tensor,
                state_indices: torch.Tensor,
                query_start_loc: torch.Tensor,
                request_distribution: torch.Tensor,
                seq_lens: torch.Tensor,
                slot_read_offsets: torch.Tensor | None = None,
                ckpt_indices: torch.Tensor | None = None,
                *step_metadata: torch.Tensor,
            ) -> torch.Tensor:
                assert len(step_metadata) == 2
                new_rec, outputs = gdn_jax_op(
                    mixed_qkv,
                    ba,
                    recurrent_state,
                    conv_weight,
                    conv_bias,
                    A_log,
                    dt_bias,
                    state_indices,
                    query_start_loc,
                    request_distribution,
                    seq_lens,
                    slot_read_offsets,
                    ckpt_indices,
                    *step_metadata,
                )
                recurrent_state.copy_(new_rec)
                return outputs

            return gdn_pack_ba_impl

        def gdn_impl(
            mixed_qkv: torch.Tensor,
            b: torch.Tensor,
            a: torch.Tensor,
            recurrent_state: torch.Tensor,
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            state_indices: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
            seq_lens: torch.Tensor,
            slot_read_offsets: torch.Tensor | None = None,
            ckpt_indices: torch.Tensor | None = None,
            *step_metadata: torch.Tensor,
        ) -> torch.Tensor:
            # Hoisted: `slot_read_offsets` / `ckpt_indices` are the step's
            # read offsets / int32 checkpoint ids, followed by the rolled
            # per-sequence inputs (see gdn_step_metadata). Checkpoint variant:
            # followed by the checkpoint offsets and blocks (and state rows).
            # Stacked variant: followed by (stacked_state_indices, layer_row).
            assert len(step_metadata) == (
                5
                if hoisted
                else 3
                if prefill_state_rows
                else 2
                if (prefill_ckpt or stacked)
                else 1
                if kernel_metadata == "layer"
                else 0
            )
            new_rec, outputs = gdn_jax_op(
                mixed_qkv,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                request_distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                *step_metadata,
            )

            # Plain donation + copy_ writeback (aliased in-place by XLA).
            recurrent_state.copy_(new_rec)

            return outputs

        return gdn_impl

    def _build_pooled_pcp_gdn_op(self, *, block_major: bool = False):
        vllm_context = get_vllm_model_wrapper_context()
        local_num_v_heads = self.num_v_heads // self.tp_size
        local_num_kq_heads = self.tp_head_geometry.local_num_kq_heads
        has_conv_bias = self.conv1d.bias is not None
        parallel_config = cast(VllmConfig, vllm_context.vllm_config).parallel_config
        interleave_size = parallel_config.cp_kv_cache_interleave_size
        if not isinstance(interleave_size, int) or interleave_size <= 0:
            raise ValueError(
                "GDN pooled PCP prefill requires cp_kv_cache_interleave_size > 0."
            )
        pcp_mesh = get_or_create_pcp_mesh(
            axis_name=_GDN_PCP_AXIS_NAME,
            tp_axis_name=_GDN_TP_AXIS_NAME,
        )
        pcp_size = get_pcp_world_size()
        if pcp_size != pcp_mesh.shape[_GDN_PCP_AXIS_NAME]:
            raise ValueError(
                f"PCP world size {pcp_size} does not match mesh shape "
                f"{pcp_mesh.shape[_GDN_PCP_AXIS_NAME]}."
            )
        if self.tp_size != pcp_mesh.shape[_GDN_TP_AXIS_NAME]:
            raise ValueError(
                f"TP size {self.tp_size} does not match mesh shape "
                f"{pcp_mesh.shape[_GDN_TP_AXIS_NAME]}."
            )
        derive_gdn_head_geometry(local_num_kq_heads, local_num_v_heads, pcp_size)

        vllm_config = cast(VllmConfig, vllm_context.vllm_config)
        d_k = self.head_k_dim
        d_v = self.head_v_dim
        kernel_size = self.conv_kernel_size
        recurrent_state_dtype = _to_jax_ssm_state_dtype(self.get_state_dtype()[1])

        def wrapped_fn(
            hidden_states: jax.Array,
            qkvz_weight: jax.Array,
            b: jax.Array,
            a: jax.Array,
            recurrent_state: jax.Array,
            conv_weight: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            qkvz_weight_scale: jax.Array | None,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            pool = kernel_view(recurrent_state) if block_major else recurrent_state
            result = run_jax_gdn_attention_pooled_pcp_prefill_projection(
                hidden_states,
                qkvz_weight,
                qkvz_weight_scale,
                b,
                a,
                pool,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                mesh=pcp_mesh,
                n_kq=local_num_kq_heads,
                n_v=local_num_v_heads,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                pool_block_tokens=vllm_config.cache_config.block_size,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
                recurrent_state_dtype=recurrent_state_dtype,
            )
            if not block_major:
                return result
            new_pool, output, z = result
            return new_pool.reshape(recurrent_state.shape), output, z

        op_name = (
            "qwen4_exp::gdn_attention_pooled_pcp_fused_"
            f"{self.prefix.replace('.', '_')}"
            f"{'_bm' if block_major else ''}"
        )
        input_partition_specs = (
            PartitionSpec(_GDN_PCP_AXIS_NAME, None),  # hidden states
            PartitionSpec(_GDN_TP_AXIS_NAME),  # QKVZ weight
            PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME),  # b
            PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME),  # a
            PartitionSpec(_GDN_PCP_TP_STATE_AXIS),  # recurrent_state pool (rank-local)
            PartitionSpec(_GDN_TP_AXIS_NAME),  # conv_weight
            (PartitionSpec(_GDN_TP_AXIS_NAME) if has_conv_bias else None),  # conv_bias
            PartitionSpec(_GDN_TP_AXIS_NAME),  # A_log
            PartitionSpec(_GDN_TP_AXIS_NAME),  # dt_bias
            PartitionSpec(),  # state_indices
            PartitionSpec(),  # query_start_loc
            PartitionSpec(),  # request_distribution
            PartitionSpec(),  # seq_lens
            PartitionSpec(_GDN_TP_AXIS_NAME),  # optional QKVZ weight scale
        )
        output_partition_specs = (
            PartitionSpec(_GDN_PCP_TP_STATE_AXIS),  # new pool
            PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME, None),  # output
            PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME, None),  # z
        )
        # Torchtpu native jax_op. The pcp_streaming wrapper adds only
        # kernel_reload's dispatcher, which GDN does not use.
        # pyrefly: ignore[no-matching-overload]
        gdn_jax_op = pallas.jax_op(
            op_name,
            wrapped_fn,
            # Keep optional operands after the pool so filtering None at the
            # TorchTPU boundary cannot change the donated tensor's index.
            donate_argnums=(4,),
            mesh=pcp_mesh,
            input_partition_specs=input_partition_specs,
            output_partition_specs=output_partition_specs,
        )

        def _fake_gdn(hidden_states, _weight, _b, _a, recurrent_state, *args, **kwargs):
            num_tokens = hidden_states.size(0)
            out_shape = (num_tokens, local_num_v_heads, self.head_v_dim)
            output = torch.empty(
                out_shape, dtype=hidden_states.dtype, device=hidden_states.device
            )
            return torch.empty_like(recurrent_state), output, torch.empty_like(output)

        gdn_jax_op.register_fake(_fake_gdn)

        def gdn_impl(
            hidden_states: torch.Tensor,
            qkvz_weight: torch.Tensor,
            qkvz_weight_scale: torch.Tensor | None,
            b: torch.Tensor,
            a: torch.Tensor,
            recurrent_state: torch.Tensor,
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            state_indices: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
            seq_lens: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            new_rec, outputs, z = gdn_jax_op(
                hidden_states,
                qkvz_weight,
                b,
                a,
                recurrent_state,
                conv_weight,
                conv_bias,
                A_log,
                dt_bias,
                state_indices,
                query_start_loc,
                request_distribution,
                seq_lens,
                qkvz_weight_scale,
            )
            # Match the non-PCP pooled path: donation aliases the Pallas
            # result to the input pool, while copy_ exposes the mutation to
            # the surrounding compiled graph without rebinding its storage.
            recurrent_state.copy_(new_rec)
            return outputs, z

        return gdn_impl

    def _require_pcp_projection_parameters(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return BF16/FP8 QKVZ parameters in canonical runtime layout."""
        if hasattr(self, "in_proj_qkv") or not hasattr(self, "in_proj_qkvz"):
            raise RuntimeError(
                "GDN pooled PCP prefill requires a combined QKVZ projection."
            )

        projection = self.in_proj_qkvz
        weight = getattr(projection, "weight", None)
        weight_scale = getattr(projection, "weight_scale", None)
        bias = getattr(projection, "bias", None)
        if weight is None or weight.ndim != 2 or bias is not None:
            raise RuntimeError(
                "GDN pooled PCP prefill requires bias-free rank-2 QKVZ weights."
            )
        if weight.dtype == torch.bfloat16:
            if weight_scale is not None:
                raise RuntimeError("BF16 QKVZ weights must not have a scale.")
        elif weight.dtype == torch.float8_e4m3fn:
            if weight_scale is None or weight_scale.dtype != torch.float32:
                raise RuntimeError("FP8 QKVZ weights require an FP32 scale.")
            from ..kernels.gdn_v3.projection_scale import (
                projection_scale_layout,
            )

            try:
                projection_scale_layout(weight.shape, weight_scale.shape)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
        else:
            raise RuntimeError(
                "GDN pooled PCP prefill requires BF16 or float8_e4m3fn QKVZ weights."
            )
        return weight, weight_scale

    def _has_active_pooled_pcp_state(self, kv_cache) -> bool:
        """Whether a PCP-configured worker owns an allocated unified pool."""
        return (
            kv_cache is not None
            and len(kv_cache) == 1
            and kv_cache[0].numel() > 0
            and self._pcp_streaming_configured
        )

    def _gated_norm_output(
        self, core_attn_out: torch.Tensor, z: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """``out_proj``'s input: this rank's heads after the gated norm."""
        local_num_v_heads = self.num_v_heads // self.tp_size
        core_attn_out = core_attn_out.view(
            num_tokens, local_num_v_heads, self.head_v_dim
        )
        core_attn_out = self.norm(core_attn_out, z)
        if envs.VLLM_TPU_C128_ROW53_FAST:
            return core_attn_out.reshape(
                num_tokens, local_num_v_heads * self.head_v_dim
            )
        return rearrange(core_attn_out, "... h d -> ... (h d)")

    def _apply_output_projection(
        self, core_attn_out: torch.Tensor, z: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        output, _ = self.out_proj(self._gated_norm_output(core_attn_out, z, num_tokens))
        return output

    def _forward_fused_pooled_pcp(
        self, hidden_states: torch.Tensor, state_pool: torch.Tensor, attn_metadata
    ) -> torch.Tensor:
        """Run the mandatory fused path for an allocated pooled PCP call."""
        if not is_pcp_streaming_attention_metadata(attn_metadata):
            raise RuntimeError(
                "PCP is configured with a unified pool, but attention "
                "metadata does not use the PCP streaming sequence layout."
            )

        gdn_pooled_pcp_op = self.gdn_pooled_pcp_op
        assert gdn_pooled_pcp_op is not None
        qkvz_weight, qkvz_weight_scale = self._require_pcp_projection_parameters()
        ba, _ = self.in_proj_ba(hidden_states)
        b, a = ba.chunk(2, dim=-1)
        b = b.contiguous()
        a = a.contiguous()

        state_indices = mamba_state_of(attn_metadata)
        assert state_indices is not None
        state_indices = self._bm_state_ids(state_indices.to(torch.int32))
        core_attn_out, z = gdn_pooled_pcp_op(
            hidden_states,
            qkvz_weight,
            qkvz_weight_scale,
            b,
            a,
            state_pool,
            self.conv1d.weight,
            self.conv1d.bias,
            self.A_log,
            self.dt_bias,
            state_indices,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
            attn_metadata.seq_lens,
        )
        num_tokens = hidden_states.size(0)
        if core_attn_out.shape[0] != num_tokens:
            raise RuntimeError("GDN op returned an incompatible output shape.")
        return self._apply_output_projection(core_attn_out, z, num_tokens)

    def forward(
        self,
        hidden_states: torch.Tensor,
        gdn_step_metadata_cache: GdnStepMetadataCache | None = None,
        sp_half: tuple[Any, int] | None = None,
        output_projection: bool = True,
    ) -> torch.Tensor:
        """``sp_half=(plan, g)``: ``hidden_states`` is token half ``g`` of a
        micro-batched sequence-parallel step (``sequence_parallel.MicroBatchPlan``,
        VLLM_TPU_SP_MICROBATCH_OVERLAP); the core runs it as a step of its own,
        after the earlier halves wrote their states.
        ``output_projection=False``: return the gated-norm output, this rank's
        heads, before ``out_proj`` (the caller projects it)."""
        num_tokens = hidden_states.size(0)
        kv_cache = self.kv_cache
        if self._has_active_pooled_pcp_state(kv_cache):
            if sp_half is not None:
                raise NotImplementedError("GDN PCP streaming with SP micro-batches")
            if not output_projection:
                raise NotImplementedError("GDN PCP streaming without out_proj")
            assert kv_cache is not None
            attn_metadata = cast(
                "dict[str, _GdnAttentionMetadata]", get_forward_context().attn_metadata
            )[self.prefix]
            return self._forward_fused_pooled_pcp(
                hidden_states,
                kv_cache[0],
                attn_metadata,
            )

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        if hasattr(self, "in_proj_qkv"):
            # pyrefly: ignore[not-callable]
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            # pyrefly: ignore[not-callable]
            z, _ = self.in_proj_z(hidden_states)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
        else:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)

            # Every checkpoint loader produces [q, k, v, z] and [b, a].
            qkv_size = self.tp_head_geometry.local_conv_dim(
                self.head_k_dim, self.head_v_dim
            )
            z_size = self.value_dim // self.tp_size
            if (
                self._pooled_pass_qkvz
                and sp_half is None
                and kv_cache is not None
                and len(kv_cache) == 1
            ):
                mixed_qkv = mixed_qkvz
                z = mixed_qkvz[:, qkv_size : qkv_size + z_size]
            else:
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            if (
                self._pooled_pack_ba
                and sp_half is None
                and kv_cache is not None
                and len(kv_cache) == 1
            ):
                b = ba
                a: torch.Tensor | None = None
            else:
                b, a = ba.chunk(2, dim=-1)
                b = b.contiguous()
                a = a.contiguous()

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        local_num_v_heads = self.num_v_heads // self.tp_size

        # During warmup or memory profiling, the kv_cache might not be allocated yet
        if kv_cache is None or kv_cache[0].numel() == 0:
            core_attn_out = torch.zeros(
                (num_tokens, local_num_v_heads, self.head_v_dim),
                dtype=mixed_qkv.dtype,
                device=mixed_qkv.device,
            )
            recurrent_state = None
        else:
            attn_metadata = cast(
                "dict[str, _GdnAttentionMetadata]", get_forward_context().attn_metadata
            )[self.prefix]

            if len(kv_cache) == 1:
                # Unified block pool: the attention-shaped pool carries the
                # ssm and conv byte-regions; state ids come from the pool
                # metadata builder.
                (recurrent_state,) = kv_cache
                md_state = mamba_state_of(attn_metadata)
                assert md_state is not None
                state_indices = self._bm_state_ids(md_state.to(torch.int32))
                # Speculative decoding: the GDN kernel's windowed segment
                # covers both 1-token decodes and speculative verify
                # windows (the batch is ordered [decode][verify][prefill]);
                # ragged paged attention keeps `request_distribution` with
                # its 1-token decode front segment.
                request_distribution = attn_metadata.request_distribution
                slot_read_offsets = getattr(
                    attn_metadata, "mamba_slot_read_offsets", None
                )
                mamba_request_distribution = getattr(
                    attn_metadata, "mamba_request_distribution", None
                )
                if mamba_request_distribution is not None:
                    request_distribution = mamba_request_distribution
                if self.num_spec > 0:
                    assert slot_read_offsets is not None, (
                        "Speculative decoding with GDN layers requires "
                        "mamba_slot_read_offsets in the attention metadata."
                    )
                query_start_loc = attn_metadata.query_start_loc
                seq_lens = attn_metadata.seq_lens
                step_key: Any = attn_metadata
                prefill_ckpt = prefill_checkpoint_of(
                    attn_metadata, state_indices.shape[0]
                )
                # VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN: halves aligned to the
                # requests' GDN tile grids (sequence_parallel.gdn_fold_halves).
                fold_half = (
                    sp_half is not None
                    and prefill_ckpt is not None
                    and sp_half[0].fold_grid > 0
                )
                if prefill_ckpt is not None and sp_half is not None and not fold_half:
                    raise NotImplementedError(
                        "VLLM_TPU_MAMBA_TAIL_FOLD with SP micro-batches needs "
                        "VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN"
                    )
                if sp_half is not None:
                    (
                        step_key,
                        query_start_loc,
                        seq_lens,
                        request_distribution,
                        slot_read_offsets,
                    ) = _half_step(
                        sp_half,
                        attn_metadata,
                        state_indices,
                        request_distribution,
                        slot_read_offsets,
                        prefill_ckpt[0] if fold_half else None,
                    )
                ckpt_indices = mamba_ckpt_of(attn_metadata)
                step_metadata: tuple[torch.Tensor, ...] = ()
                pooled_op = self.gdn_pooled_op
                prefix_rows = 0
                if a is None and (
                    prefill_ckpt is not None
                    or (
                        gdn_step_metadata_cache is not None
                        and (
                            self.gdn_pooled_kmeta_op is not None
                            or self.gdn_pooled_hoisted_op is not None
                        )
                    )
                    or self.gdn_pooled_stacked_op is None
                ):
                    b, a = ba.chunk(2, dim=-1)
                    b = b.contiguous()
                    a = a.contiguous()
                if prefill_ckpt is not None:
                    assert self.gdn_pooled_ckpt_op is not None, (
                        "mamba_prefill_ckpt without VLLM_TPU_MAMBA_TAIL_FOLD"
                    )
                    ckpt_offsets, ckpt_blocks = prefill_ckpt
                    # Same id space as the state ids (block-major pools).
                    ckpt_blocks = torch.where(
                        ckpt_blocks > 0,
                        self._bm_state_ids(ckpt_blocks),
                        torch.zeros_like(ckpt_blocks),
                    )
                    step_metadata = (ckpt_offsets, ckpt_blocks)
                    pooled_op = self.gdn_pooled_ckpt_op
                    if fold_half:
                        assert sp_half is not None
                        rows_op = getattr(self, "gdn_pooled_ckpt_rows_op", None)
                        assert rows_op is not None, (
                            "SP micro-batch halves under VLLM_TPU_MAMBA_TAIL_FOLD "
                            "without VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN"
                        )
                        step_metadata = (
                            step_key.ckpt_offsets,
                            ckpt_blocks,
                            step_key.state_rows,
                        )
                        pooled_op = rows_op
                        prefix_rows = step_key.prefix_rows
                        plan, g = sp_half
                        mixed_qkv, b, a = plan.fold_inputs(self, g, mixed_qkv, b, a)
                elif (
                    gdn_step_metadata_cache is not None
                    and self.gdn_pooled_kmeta_op is not None
                    and self.gdn_kernel_metadata_op is not None
                    and sp_half is None
                ):
                    # VLLM_TPU_GDN_STEP_KERNEL_METADATA: the first layer of the
                    # group builds both segments' kernel metadata; every layer
                    # passes it to its op.
                    kmeta_inputs = (
                        mixed_qkv,
                        b,
                        a,
                        recurrent_state,
                        self._pooled_conv_weight(),
                        self.conv1d.bias,
                        self.A_log,
                        self.dt_bias,
                        state_indices,
                        query_start_loc,
                        request_distribution,
                        seq_lens,
                        slot_read_offsets,
                        ckpt_indices,
                    )
                    kmeta_op = self.gdn_kernel_metadata_op
                    step_metadata = gdn_step_metadata_cache.get(
                        step_key,
                        lambda: (kmeta_op(*kmeta_inputs),),
                        kind="kernel",
                    )
                    pooled_op = self.gdn_pooled_kmeta_op
                elif (
                    gdn_step_metadata_cache is not None
                    and self.gdn_pooled_hoisted_op is not None
                    and self.gdn_step_metadata_op is not None
                    and slot_read_offsets is not None
                    and ckpt_indices is not None
                ):
                    # VLLM_TPU_GDN_HOIST_METADATA: the read-offset gather, the
                    # int32 casts and the PER_SEQ roll once per step and group.
                    group_inputs = (
                        slot_read_offsets,
                        state_indices,
                        query_start_loc,
                        seq_lens,
                        request_distribution,
                        ckpt_indices,
                    )
                    slot_read_offsets, ckpt_indices, *rest = (
                        gdn_step_metadata_cache.get(
                            step_key,
                            lambda: tuple(self.gdn_step_metadata_op(*group_inputs)),
                        )
                    )
                    step_metadata = tuple(rest)
                    pooled_op = self.gdn_pooled_hoisted_op
                elif sp_half is None and self.gdn_pooled_stacked_op is not None:
                    stacked_state_indices, layer_row = self._stacked_slot_rows(
                        state_indices, slot_read_offsets
                    )
                    if stacked_state_indices is not None:
                        assert layer_row is not None
                        step_metadata = (stacked_state_indices, layer_row)
                        pooled_op = (
                            self.gdn_pooled_stacked_pack_ba_op
                            if a is None
                            and self.gdn_pooled_stacked_pack_ba_op is not None
                            else self.gdn_pooled_stacked_op
                        )
                if (
                    pooled_op is self.gdn_pooled_stacked_pack_ba_op
                    and pooled_op is not None
                ):
                    core_attn_out = pooled_op(
                        mixed_qkv,
                        b,
                        recurrent_state,
                        self._pooled_conv_weight(),
                        self.conv1d.bias,
                        self.A_log,
                        self.dt_bias,
                        state_indices,
                        query_start_loc,
                        request_distribution,
                        seq_lens,
                        slot_read_offsets,
                        ckpt_indices,
                        *step_metadata,
                    )
                else:
                    if a is None:
                        b, a = ba.chunk(2, dim=-1)
                        b = b.contiguous()
                        a = a.contiguous()
                    core_attn_out = pooled_op(
                        mixed_qkv,
                        b,
                        a,
                        recurrent_state,
                        self._pooled_conv_weight(),
                        self.conv1d.bias,
                        self.A_log,
                        self.dt_bias,
                        state_indices,
                        query_start_loc,
                        request_distribution,
                        seq_lens,
                        slot_read_offsets,
                        ckpt_indices,
                        *step_metadata,
                    )
                if prefix_rows:
                    # Half A's rows in front of half B's call (recomputed).
                    core_attn_out = core_attn_out.narrow(0, prefix_rows, num_tokens)
                if core_attn_out.shape[0] != num_tokens:
                    raise RuntimeError("GDN op returned an incompatible output shape.")
            else:
                conv_state, recurrent_state = kv_cache
                # Recurrent-state slot id per persistent-batch position.
                # Compact-mamba: the mamba pool has only `_mamba_num_blocks` slots
                # (< attention `num_blocks`), so the slot id is carried explicitly
                # in `mamba_state_indices` (in [0, _mamba_num_blocks)) rather than
                # derived from the attention `block_tables[:, 0]`. Fall back to
                # `block_tables[:, 0]` only when compact sizing was skipped and
                # mamba shares the attention block pool (uniform layout).
                if mamba_state_of(attn_metadata) is not None:
                    state_indices = mamba_state_of(attn_metadata).to(torch.int32)
                else:
                    max_reqs = attn_metadata.seq_lens.shape[0]
                    max_blocks_per_req = attn_metadata.block_tables.shape[0] // max_reqs
                    block_tables_2d = torch.reshape(
                        attn_metadata.block_tables,
                        (max_reqs, max_blocks_per_req),
                    )
                    state_indices = block_tables_2d[:, 0].to(torch.int32)

                # Speculative decoding: the GDN kernel's windowed segment
                # covers both 1-token decodes and speculative verify windows
                # (the batch is ordered [decode][verify][prefill/mixed]);
                # ragged paged attention keeps using `request_distribution`
                # with its 1-token decode front segment.
                request_distribution = attn_metadata.request_distribution
                slot_read_offsets = getattr(
                    attn_metadata, "mamba_slot_read_offsets", None
                )
                mamba_request_distribution = getattr(
                    attn_metadata, "mamba_request_distribution", None
                )
                if mamba_request_distribution is not None:
                    request_distribution = mamba_request_distribution
                use_pcp_streaming = is_pcp_streaming_attention_metadata(attn_metadata)
                query_start_loc = attn_metadata.query_start_loc
                seq_lens = attn_metadata.seq_lens
                if sp_half is not None:
                    if use_pcp_streaming:
                        raise NotImplementedError(
                            "GDN PCP prefill with SP micro-batches"
                        )
                    (
                        _,
                        query_start_loc,
                        seq_lens,
                        request_distribution,
                        slot_read_offsets,
                    ) = _half_step(
                        sp_half,
                        attn_metadata,
                        state_indices,
                        request_distribution,
                        slot_read_offsets,
                    )
                if not use_pcp_streaming and self.num_spec > 0:
                    assert slot_read_offsets is not None, (
                        "Speculative decoding with GDN layers requires "
                        "mamba_slot_read_offsets in the attention metadata."
                    )

                # Execute the TorchTPU custom op
                if not use_pcp_streaming:
                    core_attn_out = self.gdn_op(
                        mixed_qkv,
                        b,
                        a,
                        conv_state,
                        recurrent_state,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        self.A_log,
                        self.dt_bias,
                        state_indices,
                        query_start_loc,
                        request_distribution,
                        seq_lens,
                        slot_read_offsets,
                    )
                else:
                    gdn_pcp_op = self.gdn_pcp_op
                    if gdn_pcp_op is None:
                        raise RuntimeError(
                            "GDN PCP prefill op was not initialized during model "
                            "loading."
                        )
                    core_attn_out = gdn_pcp_op(
                        mixed_qkv,
                        b,
                        a,
                        conv_state,
                        recurrent_state,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        self.A_log,
                        self.dt_bias,
                        state_indices,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                        attn_metadata.seq_lens,
                    )
                if core_attn_out.shape[0] != num_tokens:
                    if not use_pcp_streaming:
                        raise RuntimeError(
                            "GDN op returned an incompatible output shape."
                        )
                    start = get_pcp_rank() * num_tokens
                    core_attn_out = core_attn_out[start : start + num_tokens]

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        if not output_projection:
            return self._gated_norm_output(core_attn_out, z, num_tokens)
        return self._apply_output_projection(core_attn_out, z, num_tokens)
