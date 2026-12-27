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
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import jax
import jax.numpy as jnp
import torch
from einops import rearrange
from jax.sharding import PartitionSpec
from torch.tpu import pallas
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from vllm_torchtpu import envs
from vllm_torchtpu.block_major_pool import (
    BlockMajorPoolBindable,
    kernel_view,
    unified_block_major_enabled,
)
from vllm_torchtpu.distributed.pcp import (
    get_or_create_pcp_mesh,
    get_pcp_rank,
    get_pcp_world_size,
)
from vllm_torchtpu.gdn_pool_layout import prefill_checkpoint_enabled
from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import projection_scale
from vllm_torchtpu.kernels.gdn.head_geometry import (
    GdnHeadGeometry,
    derive_gdn_head_geometry,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import LHS_QUANT_BLOCK_SIZE
from vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils import (
    extract_mamba_step_metadata,
    get_shared_mamba_jax_op,
)
from vllm_torchtpu.layers.adapter.gdn_linear import (
    GdnColumnParallelLinear,
    GdnInterleavedColumnParallelLinear,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    mark_packed_block_fp8,
    packed_block_fp8_rows,
)
from vllm_torchtpu.layers.core.gdn_attention import (
    run_jax_gdn_attention,
    run_jax_gdn_attention_pcp_tp_prefill,
    run_jax_gdn_attention_pooled,
    run_jax_gdn_attention_pooled_pcp_prefill_projection,
    run_jax_gdn_block_pooled,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

_GDN_PCP_AXIS_NAME = "pcp"
_GDN_TP_AXIS_NAME = "tp"
_GDN_PCP_TP_STATE_AXIS = (_GDN_TP_AXIS_NAME, _GDN_PCP_AXIS_NAME)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils import (
        MambaAttentionMetadata,
    )

    class _GdnAttentionMetadata(MambaAttentionMetadata, Protocol):
        """The per-layer AttentionMetadata fields that GDN reads.

        The runner fills them with torch tensors, while AttentionMetadata
        annotates them as jax.Array.
        """

        mamba_prefill_ckpt_offsets: torch.Tensor | None
        mamba_prefill_ckpt_indices: torch.Tensor | None
        use_pcp_streaming: bool


logger = init_logger(__name__)

# gmm_v2 tiles its N dimension in multiples of the TPU lane count.
_GMM_N_ALIGN = 128


def _is_kn_block_fp8(layer: torch.nn.Module) -> bool:
    """Whether a linear layer holds a (k, n) FP8 weight with per-block scales
    [1, k_blocks, 1, n], the format `quantized_matmul` runs through gmm_v2."""
    scale = getattr(layer, "weight_scale", None)
    return (
        getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        and layer.weight.dtype == torch.float8_e4m3fn
        and scale is not None
        and scale.ndim == 4
        and getattr(layer, "bias", None) is None
    )


def _fp8_linear_method() -> type:
    """VllmFp8LinearMethodTPU; its module imports this package (custom_ops)."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    return VllmFp8LinearMethodTPU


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
    prefill_ckpt_offsets: jax.Array | None = None,
    prefill_ckpt_indices: jax.Array | None = None,
    *,
    mesh: jax.sharding.Mesh,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    recurrent_state_dtype: jnp.dtype,
    num_spec_tokens: int = 0,
) -> tuple[jax.Array, jax.Array]:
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
        prefill_ckpt_offsets=prefill_ckpt_offsets,
        prefill_ckpt_indices=prefill_ckpt_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        recurrent_state_dtype=recurrent_state_dtype,
        mesh=mesh,
        num_spec_tokens=num_spec_tokens,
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


@QwenGatedDeltaNetAttention.register_oot
class VllmGatedDeltaNetAttention(QwenGatedDeltaNetAttention, BlockMajorPoolBindable):
    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset(
        {PcpShardingPlanName.INTERLEAVED}
    )
    # `_bm_kernel`, `_bm_region`, `set_block_major_pool` and `_bm_state_ids`
    # come from BlockMajorPoolBindable.
    _checkpoint_alignment: int | None = None

    # Width of in_proj_ba appended to in_proj_qkvz by `_fuse_ba_into_qkvz`;
    # None while the two projections run as separate matmuls.
    _fused_ba_cols: int | None = None

    # conv1d.weight in the GDN kernel's [kernel_size, 1, dim] float32 layout
    # and the op that reads it, set at load when the fused projection lets
    # `_forward_fused_block` serve this layer.
    _conv_weight_t: torch.Tensor | None = None
    gdn_block_pooled_op: Callable[..., torch.Tensor] | None = None
    # gdn_block_pooled_op ending in out_proj's matmul (`_out_proj_operands`).
    gdn_block_out_proj_op: Callable[..., torch.Tensor] | None = None
    # gdn_block_out_proj_op taking in_proj's input as packed rows
    # (`linear_common.PACKED_BLOCK_FP8`).
    gdn_block_out_proj_packed_op: Callable[..., torch.Tensor] | None = None
    # in_proj_qkvz's quant method is the FP8 linear (read while tracing).
    _in_proj_fp8_method: bool = False

    # Narrowed to the layer that _create_conv1d installs.
    # pyrefly: ignore[bad-override-mutable-attribute]
    conv1d: GdnColumnParallelLinear

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_conv1d()
        # Bound by the runner during KV-cache initialization; None until then
        # (warmup/profiling runs check this).
        # vLLM's MambaBase types kv_cache as tuple[Tensor, ...].
        # pyrefly: ignore[bad-assignment]
        self.kv_cache = None
        # The wrapper context types vllm_config as object.
        vllm_config = cast(
            VllmConfig | None, get_vllm_model_wrapper_context().vllm_config
        )
        self._bm_kernel = vllm_config is not None and unified_block_major_enabled(
            vllm_config
        )
        self.gdn_op = self._build_gdn_op()
        self.gdn_pooled_op = self._build_pooled_gdn_op(block_major=self._bm_kernel)
        pcp_enabled = self._pcp_streaming_enabled()
        self._pcp_streaming_configured = pcp_enabled
        self._keep_qkvz_layout(pcp_enabled)
        self.gdn_pcp_op = (
            self._build_gdn_op(pcp_streaming=True) if pcp_enabled else None
        )
        self.gdn_pooled_pcp_op = (
            self._build_pooled_pcp_gdn_op(block_major=self._bm_kernel)
            if pcp_enabled
            else None
        )

    def _keep_qkvz_layout(self, pcp_enabled: bool) -> None:
        """Keep `in_proj_qkvz` in vLLM's [n_out, n_in] layout unless
        TPU_GDN_QKVZ_KERNEL_LAYOUT asks for the (k, n) layout without PCP.

        The pooled PCP op hands this weight straight to
        `fused_qkvz_projection_pcp_gdn` (`_require_pcp_projection_parameters`),
        which validates it as [n_out, n_in], so PCP always keeps it. Without
        PCP nothing reads it raw, and the kept layout costs the per-block FP8
        path (gmm_v2) a full weight copy every step.
        """
        if not hasattr(self, "in_proj_qkvz"):
            return
        kernel_layout = envs.TPU_GDN_QKVZ_KERNEL_LAYOUT
        if kernel_layout and pcp_enabled:
            logger.warning_once(
                "TPU_GDN_QKVZ_KERNEL_LAYOUT is ignored with prefill context "
                "parallelism: its pooled op reads in_proj_qkvz as [n_out, n_in]."
            )
        if pcp_enabled or not kernel_layout:
            setattr(self.in_proj_qkvz, KEEP_VLLM_LAYOUT_ATTR, True)

    def _prefill_ckpt_operands(
        self, attn_metadata: "_GdnAttentionMetadata"
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Returns prefill checkpoint offsets and kernel-space block IDs."""
        offsets = attn_metadata.mamba_prefill_ckpt_offsets
        ids = attn_metadata.mamba_prefill_ckpt_indices
        if offsets is None:
            assert ids is None
            return None, None
        assert ids is not None
        ids = ids.to(torch.int32)
        if self._bm_kernel:
            ids = torch.where(
                ids >= 0, self._bm_state_ids(ids), torch.full_like(ids, -1)
            )
        return offsets, ids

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
        spec = _localize_gdn_mamba_spec_for_pcp(
            spec,
            _get_pcp_size(vllm_config),
            num_kq_heads=self.tp_head_geometry.local_num_kq_heads,
            num_v_heads=self.tp_head_geometry.local_num_v_heads,
            d_k=self.head_k_dim,
            d_v=self.head_v_dim,
        )
        if prefill_checkpoint_enabled(vllm_config):
            # Gate only on config shared across all processes so every stage and
            # rank declares identical MambaSpecs (required by the scheduler).
            # Alignment is 1 because the GDN v3 kernels can export a checkpoint
            # at any query row.
            spec = dataclasses.replace(
                spec,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=1,
            )
        return spec

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        conv_state_dtype, temporal_state_dtype = super().get_state_dtype()
        # TODO: Add support for performant bf16 conv state.
        if conv_state_dtype != torch.float32:
            logger.info(
                "Overriding conv_state_dtype=%s to fp32 due to performance "
                "implications.",
                conv_state_dtype,
            )
        conv_state_dtype = torch.float32
        return conv_state_dtype, temporal_state_dtype

    def process_weights_after_loading(self) -> None:
        """Back the conv weight with a buffer of its own 3-D shape.

        The upstream layer rebinds `conv1d.weight` to an `unsqueeze(1)` view
        of the 2-D ColumnParallelLinear buffer and the sharded loader fills it
        through row slices, so the device buffer behind the Parameter stays
        2-D. torch_tpu hands a compiled executable the buffer behind each
        argument and re-materializes a shape-mismatched argument as a
        standalone `tt_jit_as_strided` program before every forward. One
        `fresh_buffer` copy at load time removes that per-step program.
        """
        w = self.conv1d.weight
        self.conv1d.weight.data = fresh_buffer(w)
        self._fuse_ba_into_qkvz()
        if self._fused_ba_cols is not None and self._norm_is_silu_gated():
            self._conv_weight_t = fresh_buffer(
                self.conv1d.weight.data.permute(2, 1, 0).to(torch.float32)
            )
            self.gdn_block_pooled_op = self._build_pooled_gdn_block_op(
                block_major=self._bm_kernel
            )
            self._in_proj_fp8_method = isinstance(
                self.in_proj_qkvz.quant_method, _fp8_linear_method()
            )
            if self._out_proj_fusable():
                self.gdn_block_out_proj_op = self._build_pooled_gdn_block_op(
                    block_major=self._bm_kernel,
                    out_size=self.out_proj.output_size_per_partition,
                )
                self.gdn_block_out_proj_packed_op = self._build_pooled_gdn_block_op(
                    block_major=self._bm_kernel,
                    out_size=self.out_proj.output_size_per_partition,
                    packed_input=True,
                )

    def _norm_is_silu_gated(self) -> bool:
        """Whether self.norm is the per-head silu-gated RMSNorm that
        `gated_rms_norm_silu` reproduces."""
        return (
            self.norm.activation in ("silu", "swish")
            and self.norm.norm_before_gate
            and self.norm.group_size is None
        )

    def _fuse_ba_into_qkvz(self) -> None:
        """Append in_proj_ba's columns to in_proj_qkvz's block-scaled FP8
        weight and scale, so that one gmm_v2 call computes both projections
        of the same input (`_project_inputs` splits the result).

        As two calls, every step pays a second kernel launch and a relayout
        of in_proj_ba's narrow (n_in, 2 * local v heads) weight and scale,
        which are not stored in gmm_v2's tiling, and a prefill step streams
        its [tokens, n_in] input twice. The fused width is padded with zero
        columns to a multiple of the lane count, so the weight keeps the
        tiled row-major layout gmm_v2 reads without a copy.
        """
        qkvz = getattr(self, "in_proj_qkvz", None)
        ba = getattr(self, "in_proj_ba", None)
        if (
            self._fused_ba_cols is not None
            or qkvz is None
            or ba is None
            or self._pcp_streaming_configured
            or not (_is_kn_block_fp8(qkvz) and _is_kn_block_fp8(ba))
        ):
            return
        if (
            type(qkvz.quant_method) is not type(ba.quant_method)
            or qkvz.weight.shape[0] != ba.weight.shape[0]
            or qkvz.weight_scale.shape[:-1] != ba.weight_scale.shape[:-1]
            or qkvz.weight_block_size != ba.weight_block_size
        ):
            return
        k_in, n_qkvz = qkvz.weight.shape
        n_ba = ba.weight.shape[1]
        pad = -(n_qkvz + n_ba) % _GMM_N_ALIGN
        device = qkvz.weight.device
        # Concatenated in bfloat16, which holds every float8_e4m3fn value
        # exactly (fresh_buffer's float8 note).
        weight = torch.cat(
            [
                qkvz.weight.to(torch.bfloat16),
                ba.weight.to(torch.bfloat16),
                torch.zeros(k_in, pad, dtype=torch.bfloat16, device=device),
            ],
            dim=1,
        ).to(qkvz.weight.dtype)
        scale = torch.cat(
            [
                qkvz.weight_scale,
                ba.weight_scale,
                torch.ones(
                    (*qkvz.weight_scale.shape[:-1], pad),
                    dtype=qkvz.weight_scale.dtype,
                    device=device,
                ),
            ],
            dim=-1,
        )
        qkvz.weight.data = fresh_buffer(weight)
        qkvz.weight_scale.data = fresh_buffer(scale)
        if device.type == "tpu":
            synchronize_tensors([qkvz.weight, qkvz.weight_scale])
        mark_packed_block_fp8(qkvz)
        self._fused_ba_cols = n_ba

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
            op_name = f"pallas::gdn_attention_pcp_{self.prefix.replace('.', '_')}"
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
            gdn_jax_op = pallas.jax_op(
                op_name,
                wrapped_fn,
                donate_argnums=(3, 4),
                mesh=pcp_mesh,
                input_partition_specs=input_partition_specs,
                output_partition_specs=output_partition_specs,
            )
        else:
            op_name = f"pallas::gdn_attention_{self.prefix.replace('.', '_')}"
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

    def _build_pooled_gdn_op(self, *, block_major: bool = False):
        vllm_context = get_vllm_model_wrapper_context()
        local_num_v_heads = self.num_v_heads // self.tp_size
        vllm_config = cast(VllmConfig, vllm_context.vllm_config)
        mesh = vllm_context.mesh
        n_kq = self.tp_head_geometry.local_num_kq_heads
        d_k = self.head_k_dim
        d_v = self.head_v_dim
        kernel_size = self.conv_kernel_size
        recurrent_state_dtype = _to_jax_ssm_state_dtype(self.get_state_dtype()[1])
        # Speculative decoding: verify windows run in the GDN kernel's SPEC
        # mode with one state checkpoint per window position kept inside
        # the request's state block; rejected drafts are rolled back by
        # checkpoint selection (see TPUModelRunner.mamba_slot_read_offsets).
        num_spec_tokens = self.num_spec

        # Written out rather than functools.partial so pool_block_tokens is
        # read per call instead of at build time; pallas.jax_op requires a
        # fully annotated signature, so the operands are spelled out.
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
            prefill_ckpt_offsets: jax.Array | None = None,
            prefill_ckpt_indices: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array]:
            # Fold the `(num_blocks, rows_per_block, *page)` block-major pool so
            # pool adapters index flat kernel blocks along dim 0; both reshapes
            # compile to zero-copy bitcasts on the donated buffer.
            pool = kernel_view(recurrent_state) if block_major else recurrent_state
            result = gdn_attention_pooled_core_tpu(
                mixed_qkv,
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
                prefill_ckpt_offsets,
                prefill_ckpt_indices,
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
                num_spec_tokens=num_spec_tokens,
            )
            if not block_major:
                return result
            new_pool, output = result
            return new_pool.reshape(recurrent_state.shape), output

        # The recurrent state (arg 3) is the attention-shaped pool: the ssm
        # and conv byte-regions are read/written through it by the pool
        # adapters, so it is the only donated input. In-place donation
        # aliases its program-level output to the input buffer so the
        # ~pool-sized update is not double-counted at compile.
        return get_shared_mamba_jax_op(
            "gdn_attention_pooled_bm" if block_major else "gdn_attention_pooled",
            (
                id(mesh),
                id(vllm_config),
                n_kq,
                local_num_v_heads,
                d_k,
                d_v,
                kernel_size,
                recurrent_state_dtype,
                num_spec_tokens,
            ),
            wrapped_fn,
            (local_num_v_heads, d_v),
            donate_argnums=(3,),
        )

    def _build_pooled_gdn_block_op(
        self,
        *,
        block_major: bool = False,
        out_size: int | None = None,
        packed_input: bool = False,
    ):
        """The pooled GDN op from the fused projection output to out_proj's
        operand (`run_jax_gdn_block_pooled`): split, kernel and gated norm.
        With `out_size`, the op also takes out_proj's FP8 weight and scale
        and returns its unreduced `[num_tokens, out_size]` product; then it
        may also take the fused in_proj's weight and scale, and its first
        operand is in_proj's input (`_in_proj_operands`), with `packed_input`
        as `linear_common.PACKED_BLOCK_FP8` rows."""
        vllm_context = get_vllm_model_wrapper_context()
        local_num_v_heads = self.num_v_heads // self.tp_size
        vllm_config = cast(VllmConfig, vllm_context.vllm_config)
        mesh = vllm_context.mesh
        n_kq = self.tp_head_geometry.local_num_kq_heads
        d_k = self.head_k_dim
        d_v = self.head_v_dim
        kernel_size = self.conv_kernel_size
        recurrent_state_dtype = _to_jax_ssm_state_dtype(self.get_state_dtype()[1])
        num_spec_tokens = self.num_spec
        norm_eps = float(self.norm.eps)

        # Spelled out for pallas.jax_op, like _build_pooled_gdn_op's.
        def wrapped_fn(
            mixed_qkvzba: jax.Array,
            recurrent_state: jax.Array,
            conv_weight_t: jax.Array,
            conv_bias: jax.Array | None,
            A_log: jax.Array,
            dt_bias: jax.Array,
            norm_weight: jax.Array,
            state_indices: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            seq_lens: jax.Array,
            slot_read_offsets: jax.Array | None = None,
            ckpt_indices: jax.Array | None = None,
            prefill_ckpt_offsets: jax.Array | None = None,
            prefill_ckpt_indices: jax.Array | None = None,
            out_proj_weight: jax.Array | None = None,
            out_proj_scale: jax.Array | None = None,
            in_proj_weight: jax.Array | None = None,
            in_proj_scale: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array]:
            pool = kernel_view(recurrent_state) if block_major else recurrent_state
            new_pool, output = run_jax_gdn_block_pooled(
                mixed_qkvzba,
                pool,
                conv_weight_t,
                conv_bias,
                A_log,
                dt_bias,
                norm_weight,
                state_indices,
                query_start_loc,
                distribution,
                seq_lens,
                slot_read_offsets,
                ckpt_indices,
                mesh=mesh,
                n_kq=n_kq,
                n_v=local_num_v_heads,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                # Read per call, as in _build_pooled_gdn_op.
                pool_block_tokens=vllm_config.cache_config.block_size,
                norm_eps=norm_eps,
                recurrent_state_dtype=recurrent_state_dtype,
                num_spec_tokens=num_spec_tokens,
                prefill_ckpt_offsets=prefill_ckpt_offsets,
                prefill_ckpt_indices=prefill_ckpt_indices,
                out_proj_weight=out_proj_weight,
                out_proj_scale=out_proj_scale,
                in_proj_weight=in_proj_weight,
                in_proj_scale=in_proj_scale,
            )
            if block_major:
                new_pool = new_pool.reshape(recurrent_state.shape)
            return new_pool, output

        op_prefix = "gdn_block_pooled_bm" if block_major else "gdn_block_pooled"
        if out_size is not None:
            op_prefix += "_out_proj"
        if packed_input:
            op_prefix += "_packed"
        return get_shared_mamba_jax_op(
            op_prefix,
            (
                id(mesh),
                id(vllm_config),
                n_kq,
                local_num_v_heads,
                d_k,
                d_v,
                kernel_size,
                recurrent_state_dtype,
                num_spec_tokens,
                norm_eps,
            ),
            wrapped_fn,
            local_num_v_heads * d_v if out_size is None else out_size,
            donate_argnums=(1,),
            out_dtype=torch.bfloat16 if packed_input else None,
        )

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
            prefill_ckpt_offsets: jax.Array | None = None,
            prefill_ckpt_indices: jax.Array | None = None,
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
                prefill_ckpt_offsets=prefill_ckpt_offsets,
                prefill_ckpt_indices=prefill_ckpt_indices,
            )
            if not block_major:
                return result
            new_pool, output, z = result
            return new_pool.reshape(recurrent_state.shape), output, z

        op_name = (
            "pallas::gdn_attention_pooled_pcp_fused_"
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
            PartitionSpec(),  # optional prefill checkpoint offsets
            PartitionSpec(),  # optional prefill checkpoint block ids
        )
        output_partition_specs = (
            PartitionSpec(_GDN_PCP_TP_STATE_AXIS),  # new pool
            PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME, None),  # output
            PartitionSpec(_GDN_PCP_AXIS_NAME, _GDN_TP_AXIS_NAME, None),  # z
        )
        # Torchtpu native jax_op. The pcp_streaming wrapper adds only
        # kernel_reload's dispatcher, which GDN does not use.
        gdn_jax_op = pallas.jax_op(
            op_name,
            wrapped_fn,
            # Keep optional operands after the pool so filtering None at the
            # TorchTPU boundary cannot change the donated tensor's index.
            donate_argnums=(4,),
            mesh=pcp_mesh,
            input_partition_specs=cast(Any, input_partition_specs),
            output_partition_specs=cast(Any, output_partition_specs),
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
            prefill_ckpt_offsets: torch.Tensor | None = None,
            prefill_ckpt_indices: torch.Tensor | None = None,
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
                prefill_ckpt_offsets,
                prefill_ckpt_indices,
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
            try:
                projection_scale.projection_scale_layout(
                    weight.shape, weight_scale.shape
                )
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

    def _apply_output_projection(
        self, core_attn_out: torch.Tensor, z: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        local_num_v_heads = self.num_v_heads // self.tp_size
        core_attn_out = core_attn_out.view(
            num_tokens, local_num_v_heads, self.head_v_dim
        )
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        output, _ = self.out_proj(core_attn_out)
        return output

    def _forward_fused_pooled_pcp(
        self, hidden_states: torch.Tensor, state_pool: torch.Tensor, attn_metadata
    ) -> torch.Tensor:
        """Run the mandatory fused path for an allocated pooled PCP call."""
        if not attn_metadata.use_pcp_streaming:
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

        state_indices = attn_metadata.mamba_state_indices
        assert state_indices is not None
        state_indices = self._bm_state_ids(state_indices.to(torch.int32))
        prefill_ckpt_offsets, prefill_ckpt_indices = self._prefill_ckpt_operands(
            attn_metadata
        )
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
            prefill_ckpt_offsets,
            prefill_ckpt_indices,
        )
        num_tokens = hidden_states.size(0)
        if core_attn_out.shape[0] != num_tokens:
            raise RuntimeError("GDN op returned an incompatible output shape.")
        return self._apply_output_projection(core_attn_out, z, num_tokens)

    def takes_packed_block_fp8_input(self) -> bool:
        """Whether `forward` takes a `linear_common.PACKED_BLOCK_FP8`
        activation: every input projection takes one, and the pooled PCP
        path, which needs the bf16 rows, is off."""
        if self._pcp_streaming_configured:
            return False
        if hasattr(self, "in_proj_qkv"):
            linears = [self.in_proj_qkv, self.in_proj_ba, self.in_proj_z]
        else:
            linears = [self.in_proj_qkvz]
            if self._fused_ba_cols is None:
                linears.append(self.in_proj_ba)
        return all(
            isinstance(linear.quant_method, _fp8_linear_method())
            and linear.quant_method.takes_packed_block_fp8(linear)
            for linear in linears
        )

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        kv_cache = self.kv_cache
        if self._has_active_pooled_pcp_state(kv_cache):
            if isinstance(hidden_states, QuantizedActivation):
                raise NotImplementedError("Pooled PCP GDN takes bf16 rows only")
            assert kv_cache is not None
            attn_metadata = cast(
                "dict[str, _GdnAttentionMetadata]", get_forward_context().attn_metadata
            )[self.prefix]
            return self._forward_fused_pooled_pcp(
                hidden_states,
                kv_cache[0],
                attn_metadata,
            )

        if (
            self._conv_weight_t is not None
            and kv_cache is not None
            and len(kv_cache) == 1
            and kv_cache[0].numel() > 0
        ):
            return self._forward_fused_block(hidden_states, kv_cache[0])

        mixed_qkv, z, b, a = self._project_inputs(hidden_states)
        return self.forward_projected(mixed_qkv, z, b, a)

    def _forward_fused_block(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        state_pool: torch.Tensor,
    ) -> torch.Tensor:
        """Fused in_proj, then one op from its output to out_proj's operand
        (`gdn_block_pooled_op`), then out_proj; the unified pool path only.
        Where out_proj (and in_proj) qualify, the op runs them itself
        (`gdn_block_out_proj_op`) and this only all-reduces its product."""
        attn_metadata = cast(
            "dict[str, _GdnAttentionMetadata]", get_forward_context().attn_metadata
        )[self.prefix]
        assert attn_metadata.mamba_state_indices is not None
        state_indices, query_start_loc, request_distribution, seq_lens = (
            extract_mamba_step_metadata(self.prefix, attn_metadata)
        )
        state_indices = self._bm_state_ids(state_indices)
        slot_read_offsets = getattr(attn_metadata, "mamba_slot_read_offsets", None)
        if self.num_spec > 0:
            assert slot_read_offsets is not None, (
                "Speculative decoding with GDN layers requires "
                "mamba_slot_read_offsets in the attention metadata."
            )
        ckpt_indices = getattr(attn_metadata, "mamba_ckpt_indices", None)
        prefill_ckpt_offsets, prefill_ckpt_indices = self._prefill_ckpt_operands(
            attn_metadata
        )
        out_proj_operands = (
            self._out_proj_operands() if self.gdn_block_out_proj_op else None
        )
        in_proj_operands = None
        packed = isinstance(hidden_states, QuantizedActivation)
        if out_proj_operands is not None:
            assert self.gdn_block_out_proj_op is not None
            block_op = self.gdn_block_out_proj_op
            in_proj_operands = self._in_proj_operands()
        else:
            assert self.gdn_block_pooled_op is not None
            block_op = self.gdn_block_pooled_op
        if in_proj_operands is not None and packed:
            # The op runs in_proj on the packed rows (gmm_v2 reads them in place).
            assert self.gdn_block_out_proj_packed_op is not None
            block_op = self.gdn_block_out_proj_packed_op
            block_input = packed_block_fp8_rows(
                hidden_states, in_proj_operands[0].shape[0]
            )
        elif in_proj_operands is not None:
            # The op runs in_proj itself (in the GDN kernel where it can).
            block_input = hidden_states
        else:
            block_input, _ = self.in_proj_qkvz(hidden_states)
        output = block_op(
            block_input,
            state_pool,
            self._conv_weight_t,
            self.conv1d.bias,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            state_indices,
            query_start_loc,
            request_distribution,
            seq_lens,
            slot_read_offsets,
            ckpt_indices,
            prefill_ckpt_offsets,
            prefill_ckpt_indices,
            *(out_proj_operands or ()),
            *(in_proj_operands or ()),
        )
        if output.shape[0] != block_input.size(0):
            raise RuntimeError("GDN block op returned an incompatible output shape.")
        if out_proj_operands is None:
            output, _ = self.out_proj(output)
        elif self.out_proj.reduce_results and self.out_proj.tp_size > 1:
            # The rest of RowParallelLinear.forward (no bias: _out_proj_operands).
            output = tensor_model_parallel_all_reduce(output)
        return output

    def _out_proj_fusable(self) -> bool:
        """Whether out_proj is an FP8 linear with no bias or LoRA, i.e. may
        end the block op; its weights qualify after loading
        (`_out_proj_operands`)."""
        # fp8 imports this package (custom_ops), so it is imported here.
        from vllm_torchtpu.layers.adapter.quantization.fp8 import (
            ATTN_OUT_FENCE_OP_ATTR,
        )

        out_proj = self.out_proj
        return (
            isinstance(out_proj, RowParallelLinear)
            and isinstance(out_proj.quant_method, _fp8_linear_method())
            and out_proj.bias is None
            and out_proj.input_is_parallel
            and getattr(out_proj, ATTN_OUT_FENCE_OP_ATTR, None) is None
        )

    def _in_proj_operands(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The fused in_proj's weight and scale when the block op can run its
        matmul: the (k, n) FP8 block format quantized_matmul runs through
        gmm_v2 (`_is_kn_block_fp8`, which `_fuse_ba_into_qkvz` required), with
        512-row quant blocks and an ungathered output."""
        in_proj = self.in_proj_qkvz
        if (
            not self._in_proj_fp8_method
            or in_proj.gather_output
            or not _is_kn_block_fp8(in_proj)
        ):
            return None
        weight, scale = in_proj.weight, in_proj.weight_scale
        k, n = weight.shape
        # The kernel scales each lhs block by its own weight-scale row, so the
        # weight's quant blocks must be gmm_v2's lhs blocks.
        qbs = LHS_QUANT_BLOCK_SIZE
        if k % qbs or tuple(scale.shape) != (1, k // qbs, 1, n):
            return None
        if scale.dtype != torch.float32:
            return None
        return weight, scale

    def _out_proj_operands(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """out_proj's weight and scale when the block op can end in its
        matmul: quantized_matmul runs it on gmm_v2 (canonical (k, n) FP8
        weight, blockwise scale) with one quant block over the rank's
        contraction. Checked per call: the loader may quantize out_proj after
        this layer's process_weights_after_loading."""
        out_proj = self.out_proj
        if not getattr(out_proj, WEIGHT_FLIPPED_ATTR, False) or getattr(
            out_proj, KEEP_VLLM_LAYOUT_ATTR, False
        ):
            return None
        weight, scale = out_proj.weight, getattr(out_proj, "weight_scale", None)
        k = self.num_v_heads // self.tp_size * self.head_v_dim
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight.ndim != 2
            or weight.shape[0] != k
            or scale is None
            or scale.dtype != torch.float32
            or tuple(scale.shape) != (1, 1, 1, weight.shape[1])
            or weight.shape[1] != out_proj.output_size_per_partition
        ):
            return None
        return weight, scale

    def _project_inputs(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Part 1, the input projection: (mixed_qkv, z, b, a)."""
        if hasattr(self, "in_proj_qkv"):
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            z, _ = self.in_proj_z(hidden_states)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
        else:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)

            # Every checkpoint loader produces [q, k, v, z] and [b, a].
            qkv_size = self.tp_head_geometry.local_conv_dim(
                self.head_k_dim, self.head_v_dim
            )
            z_size = self.value_dim // self.tp_size
            qkvz_size = qkv_size + z_size
            if self._fused_ba_cols is None:
                ba, _ = self.in_proj_ba(hidden_states)
            else:
                ba = mixed_qkvz[..., qkvz_size : qkvz_size + self._fused_ba_cols]
                mixed_qkvz = mixed_qkvz[..., :qkvz_size]
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
        return mixed_qkv, z, b, a

    def forward_projected(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        """Parts 2 and 3, given _project_inputs' outputs."""
        num_tokens = mixed_qkv.size(0)
        kv_cache = self.kv_cache
        if self._has_active_pooled_pcp_state(kv_cache):
            raise NotImplementedError(
                "forward_projected does not support pooled PCP; use forward."
            )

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
                assert attn_metadata.mamba_state_indices is not None
                (
                    state_indices,
                    query_start_loc,
                    request_distribution,
                    seq_lens,
                ) = extract_mamba_step_metadata(self.prefix, attn_metadata)
                state_indices = self._bm_state_ids(state_indices)
                slot_read_offsets = getattr(
                    attn_metadata, "mamba_slot_read_offsets", None
                )
                if self.num_spec > 0:
                    assert slot_read_offsets is not None, (
                        "Speculative decoding with GDN layers requires "
                        "mamba_slot_read_offsets in the attention metadata."
                    )
                ckpt_indices = getattr(attn_metadata, "mamba_ckpt_indices", None)
                prefill_ckpt_offsets, prefill_ckpt_indices = (
                    self._prefill_ckpt_operands(attn_metadata)
                )
                core_attn_out = self.gdn_pooled_op(
                    mixed_qkv,
                    b,
                    a,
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
                    ckpt_indices,
                    prefill_ckpt_offsets,
                    prefill_ckpt_indices,
                )
                if core_attn_out.shape[0] != num_tokens:
                    raise RuntimeError("GDN op returned an incompatible output shape.")
            else:
                conv_state, recurrent_state = kv_cache
                assert attn_metadata.mamba_prefill_ckpt_offsets is None, (
                    "GDN prefill checkpoints need the unified KV pool."
                )
                (
                    state_indices,
                    query_start_loc,
                    request_distribution,
                    seq_lens,
                ) = extract_mamba_step_metadata(self.prefix, attn_metadata)
                slot_read_offsets = getattr(
                    attn_metadata, "mamba_slot_read_offsets", None
                )
                use_pcp_streaming = attn_metadata.use_pcp_streaming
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
        return self._apply_output_projection(core_attn_out, z, num_tokens)
