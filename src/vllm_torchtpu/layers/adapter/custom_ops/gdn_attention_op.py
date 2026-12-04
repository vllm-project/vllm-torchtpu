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
import itertools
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

from vllm_torchtpu import envs
from vllm_torchtpu.block_major_pool import (
    BlockMajorPoolBindable,
    kernel_view,
    manager_ids_from_flat,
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
from vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils import (
    extract_mamba_step_metadata,
    get_shared_mamba_jax_op,
)
from vllm_torchtpu.layers.adapter.gdn_linear import (
    GdnColumnParallelLinear,
    GdnInterleavedColumnParallelLinear,
)
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.core.gdn_attention import (
    run_jax_gdn_attention,
    run_jax_gdn_attention_pcp_tp_prefill,
    run_jax_gdn_attention_pooled,
    run_jax_gdn_attention_pooled_bf16,
    run_jax_gdn_attention_pooled_fp8,
    run_jax_gdn_attention_pooled_pcp_prefill_projection,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    is_pcp_streaming_attention_metadata,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.utils import fresh_buffer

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


logger = init_logger(__name__)


_shared_gdn_fp8_ops: dict[tuple[Any, ...], Any] = {}
_shared_gdn_fp8_op_ids = itertools.count()


def _gdn_fp8_fallback_epilogue(
    out_2d: jax.Array,
    qkvz: jax.Array,
    norm_weight: jax.Array,
    *,
    eps: float,
    z_offset: int,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.layers.adapter.fused_fp8_act_quant import (
        _rmsnorm_gated_3d_raw_z_jax,
    )

    return _rmsnorm_gated_3d_raw_z_jax(out_2d, qkvz, norm_weight, eps, z_offset)


def _gdn_bf16_fallback_epilogue(
    out_2d: jax.Array,
    qkvz: jax.Array,
    norm_weight: jax.Array,
    *,
    eps: float,
    z_offset: int,
) -> jax.Array:
    """Bit-exact z-gated RMSNorm BF16 epilogue for fallback paths."""
    num_rows, width = out_2d.shape
    head_dim = norm_weight.shape[0]
    num_heads = width // head_dim
    xf = out_2d.reshape(num_rows, num_heads, head_dim).astype(jnp.float32)
    zf = (
        qkvz[:num_rows, z_offset : z_offset + width]
        .reshape(num_rows, num_heads, head_dim)
        .astype(jnp.float32)
    )
    sz = zf * jax.nn.sigmoid(zf)
    w = norm_weight.astype(jnp.float32).reshape(1, 1, head_dim)
    msq = jnp.sum(xf * xf, axis=-1, keepdims=True) * (1.0 / float(head_dim))
    yh = (xf * jax.lax.rsqrt(msq + eps) * w * sz).astype(out_2d.dtype)
    return yh.reshape(num_rows, width)


def gdn_attention_pooled_fp8_core_tpu(
    mixed_qkvz: jax.Array,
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
    norm_weight: jax.Array,
    slot_read_offsets: jax.Array | None = None,
    ckpt_indices: jax.Array | None = None,
    prefill_ckpt_offsets: jax.Array | None = None,
    prefill_ckpt_indices: jax.Array | None = None,
    slot_replay_meta: jax.Array | None = None,
    must_materialize: jax.Array | None = None,
    *,
    mesh: jax.sharding.Mesh,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    out_norm_eps: float,
    fallback_epilogue_fn: Any,
    recurrent_state_dtype: jnp.dtype,
    num_spec_tokens: int = 0,
    meta_state_indices: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return run_jax_gdn_attention_pooled_fp8(
        mixed_qkvz,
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
        norm_weight,
        slot_read_offsets,
        ckpt_indices,
        prefill_ckpt_offsets=prefill_ckpt_offsets,
        prefill_ckpt_indices=prefill_ckpt_indices,
        slot_replay_meta=slot_replay_meta,
        must_materialize=must_materialize,
        meta_state_indices=meta_state_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        out_norm_eps=out_norm_eps,
        fallback_epilogue_fn=fallback_epilogue_fn,
        recurrent_state_dtype=recurrent_state_dtype,
        mesh=mesh,
        num_spec_tokens=num_spec_tokens,
    )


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
    slot_replay_meta: jax.Array | None = None,
    must_materialize: jax.Array | None = None,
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
    meta_state_indices: jax.Array | None = None,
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
        slot_replay_meta=slot_replay_meta,
        must_materialize=must_materialize,
        meta_state_indices=meta_state_indices,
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
    # `_bm_kernel`, `_bm_region`, `set_block_major_pool` and `_bm_state_ids`
    # come from BlockMajorPoolBindable.
    _checkpoint_alignment: int | None = None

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
        self._gdn_pooled_fp8_op = None
        self._gdn_pooled_bf16_op = None
        self._tpu_gdn_bf16_epi_slot: list[torch.Tensor | None] | None = None
        self._tpu_gdn_bf16_epi_qkvz_dim = 0
        if (
            envs.TPU_GDN_FUSED_FP8_EPILOGUE
            and envs.TPU_GDN_SCHUR_TRI_INV
            and self.conv_kernel_size == 4
            and hasattr(self, "norm")
            and hasattr(self.norm, "eps")
        ):
            self._get_pooled_gdn_fp8_op(
                eps=float(self.norm.eps),
                z_offset=self.tp_head_geometry.local_conv_dim(
                    self.head_k_dim, self.head_v_dim
                ),
            )
        pcp_enabled = self._pcp_streaming_enabled()
        self._pcp_streaming_configured = pcp_enabled
        if envs.TPU_GDN_FUSED_BF16_EPILOGUE:
            if envs.TPU_GDN_FUSED_FP8_EPILOGUE:
                logger.warning_once(
                    "Ignoring TPU_GDN_FUSED_BF16_EPILOGUE=1 because "
                    "TPU_GDN_FUSED_FP8_EPILOGUE is enabled."
                )
            elif not envs.TPU_GDN_SCHUR_TRI_INV:
                logger.warning_once(
                    "Ignoring TPU_GDN_FUSED_BF16_EPILOGUE=1 because "
                    "TPU_GDN_SCHUR_TRI_INV is not enabled."
                )
            elif self._is_bf16_epi_eligible(pcp_enabled):
                qkv_size = self.tp_head_geometry.local_conv_dim(
                    self.head_k_dim, self.head_v_dim
                )
                v_dim = (self.num_v_heads // self.tp_size) * self.head_v_dim
                self._get_pooled_gdn_bf16_op(
                    eps=float(self.norm.eps),
                    z_offset=qkv_size,
                )
                self._tpu_gdn_bf16_epi_slot = [None]
                self._tpu_gdn_bf16_epi_qkvz_dim = qkv_size + v_dim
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
        # TODO(kyuyeunk): Add support for performant bf16 conv state.
        if conv_state_dtype != torch.float32:
            logger.info(
                "Overriding conv_state_dtype=%s to fp32 due to performance "
                "implications.",
                conv_state_dtype,
            )
        conv_state_dtype = torch.float32
        return conv_state_dtype, temporal_state_dtype

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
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
            slot_replay_meta: jax.Array | None = None,
            must_materialize: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array]:
            # Fold the `(num_blocks, rows_per_block, *page)` block-major pool so
            # pool adapters index flat kernel blocks along dim 0; both reshapes
            # compile to zero-copy bitcasts on the donated buffer.
            pool_block_tokens = vllm_config.cache_config.block_size
            pool = kernel_view(recurrent_state) if block_major else recurrent_state
            allow_bm_spec = block_major and envs.VLLM_TPU_BLOCK_MAJOR_KV_SPEC
            meta_state_indices = None
            if block_major and (
                slot_read_offsets is not None or slot_replay_meta is not None
            ):
                split = max(1, int(pool_block_tokens) // int(recurrent_state.shape[2]))
                num_pools = max(1, int(recurrent_state.shape[1]) // split)
                meta_state_indices = manager_ids_from_flat(state_indices, num_pools)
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
                slot_replay_meta if (not block_major or allow_bm_spec) else None,
                must_materialize if (not block_major or allow_bm_spec) else None,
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
                pool_block_tokens=pool_block_tokens,
                recurrent_state_dtype=recurrent_state_dtype,
                num_spec_tokens=num_spec_tokens,
                meta_state_indices=meta_state_indices,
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
                envs.TPU_GDN_SPEC_DEFERRED_REPLAY,
            ),
            wrapped_fn,
            (local_num_v_heads, d_v),
            donate_argnums=(3,),
        )

    def _is_bf16_epi_eligible(self, pcp_enabled: bool) -> bool:
        """Whether this layer can fuse RMSNormGated into the pooled GDN super-tile."""
        if (
            pcp_enabled
            or self.conv_kernel_size != 4
            or hasattr(self, "in_proj_qkv")
            or getattr(self, "in_proj_qkvz", None) is None
            or getattr(self, "in_proj_ba", None) is None
        ):
            return False
        norm = getattr(self, "norm", None)
        nw = getattr(norm, "weight", None)
        if (
            norm is None
            or not hasattr(norm, "eps")
            or not isinstance(nw, torch.Tensor)
            or nw.ndim != 1
            or nw.shape[0] != self.head_v_dim
            or getattr(norm, "group_size", None) is not None
            or not bool(getattr(norm, "norm_before_gate", False))
            or getattr(norm, "activation", None) not in ("silu", "swish")
            or getattr(norm, "bias", None) is not None
        ):
            return False
        local_num_v_heads = self.num_v_heads // self.tp_size
        v_dim = local_num_v_heads * self.head_v_dim
        qkv_size = self.tp_head_geometry.local_conv_dim(
            self.head_k_dim, self.head_v_dim
        )
        return self.head_v_dim % 128 == 0 and v_dim % 128 == 0 and qkv_size > 0

    def _get_pooled_gdn_epi_op(
        self,
        *,
        eps: float,
        z_offset: int,
        emit_fp8_epilogue: bool,
    ):
        attr_name = "_gdn_pooled_fp8_op" if emit_fp8_epilogue else "_gdn_pooled_bf16_op"
        cached = getattr(self, attr_name, None)
        if cached is not None:
            return cached
        block_major = self._bm_kernel
        vllm_context = get_vllm_model_wrapper_context()
        local_num_v_heads = self.num_v_heads // self.tp_size
        vllm_config = cast(VllmConfig, vllm_context.vllm_config)
        mesh = vllm_context.mesh
        n_kq = self.tp_head_geometry.local_num_kq_heads
        d_k = self.head_k_dim
        d_v = self.head_v_dim
        v_dim = local_num_v_heads * d_v
        kernel_size = self.conv_kernel_size
        recurrent_state_dtype = _to_jax_ssm_state_dtype(self.get_state_dtype()[1])
        num_spec_tokens = self.num_spec
        fallback_fn = functools.partial(
            _gdn_fp8_fallback_epilogue
            if emit_fp8_epilogue
            else _gdn_bf16_fallback_epilogue,
            eps=eps,
            z_offset=z_offset,
        )
        run_jax_fn = (
            run_jax_gdn_attention_pooled_fp8
            if emit_fp8_epilogue
            else run_jax_gdn_attention_pooled_bf16
        )

        # Keep norm_weight after all per-sequence metadata args so FX lifts
        # metadata placeholders before norm.weight (matching unfused buckets),
        # while keeping every None-able operand after donate_argnums=(3,).
        def wrapped_fn(
            mixed_qkvz: jax.Array,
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
            prefill_ckpt_offsets: jax.Array | None,
            prefill_ckpt_indices: jax.Array | None,
            slot_replay_meta: jax.Array | None,
            must_materialize: jax.Array | None,
            norm_weight: jax.Array,
        ):
            pool_block_tokens = vllm_config.cache_config.block_size
            pool = kernel_view(recurrent_state) if block_major else recurrent_state
            allow_bm_spec = block_major and envs.VLLM_TPU_BLOCK_MAJOR_KV_SPEC
            meta_state_indices = None
            if block_major and (
                slot_read_offsets is not None or slot_replay_meta is not None
            ):
                split = max(1, int(pool_block_tokens) // int(recurrent_state.shape[2]))
                num_pools = max(1, int(recurrent_state.shape[1]) // split)
                meta_state_indices = manager_ids_from_flat(state_indices, num_pools)
            res = run_jax_fn(
                mixed_qkvz,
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
                norm_weight,
                slot_read_offsets,
                ckpt_indices,
                prefill_ckpt_offsets=prefill_ckpt_offsets,
                prefill_ckpt_indices=prefill_ckpt_indices,
                slot_replay_meta=slot_replay_meta
                if (not block_major or allow_bm_spec)
                else None,
                must_materialize=must_materialize
                if (not block_major or allow_bm_spec)
                else None,
                meta_state_indices=meta_state_indices,
                mesh=mesh,
                n_kq=n_kq,
                n_v=local_num_v_heads,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                pool_block_tokens=pool_block_tokens,
                out_norm_eps=eps,
                fallback_epilogue_fn=fallback_fn,
                recurrent_state_dtype=recurrent_state_dtype,
                num_spec_tokens=num_spec_tokens,
            )
            if emit_fp8_epilogue:
                new_pool, xq, xs = res
                if block_major:
                    new_pool = new_pool.reshape(recurrent_state.shape)
                return new_pool, xq, xs
            new_pool, y_bf16 = res
            if block_major:
                new_pool = new_pool.reshape(recurrent_state.shape)
            return new_pool, y_bf16

        wrapped_fn.__annotations__["return"] = (
            tuple[jax.Array, jax.Array, jax.Array]
            if emit_fp8_epilogue
            else tuple[jax.Array, jax.Array]
        )

        mode_tag = "fp8" if emit_fp8_epilogue else "bf16"
        op_prefix = (
            f"gdn_attention_pooled_{mode_tag}_bm"
            if block_major
            else f"gdn_attention_pooled_{mode_tag}"
        )
        cache_key = (
            op_prefix,
            id(mesh),
            id(vllm_config),
            n_kq,
            local_num_v_heads,
            d_k,
            d_v,
            kernel_size,
            recurrent_state_dtype,
            num_spec_tokens,
            eps,
            z_offset,
            envs.TPU_GDN_SPEC_DEFERRED_REPLAY,
            envs.TPU_GDN_SCHUR_TRI_INV,
            envs.TPU_GDN_FAST_PREFILL_MATH,
        )
        jax_op = _shared_gdn_fp8_ops.get(cache_key)
        if jax_op is None:
            op_name = f"pallas::{op_prefix}_{next(_shared_gdn_fp8_op_ids)}"
            jax_op = pallas.jax_op(op_name, wrapped_fn, donate_argnums=(3,))

            def _fake_gdn_epi(*args: Any, **_kwargs: Any):
                first_tensor = cast(torch.Tensor, args[0])
                num_tokens = first_tensor.size(0)
                if emit_fp8_epilogue:
                    return (
                        torch.empty_like(cast(torch.Tensor, args[3])),
                        torch.empty(
                            (num_tokens, v_dim),
                            dtype=torch.float8_e4m3fn,
                            device=first_tensor.device,
                        ),
                        torch.empty(
                            (num_tokens,),
                            dtype=torch.float32,
                            device=first_tensor.device,
                        ),
                    )
                return (
                    torch.empty_like(cast(torch.Tensor, args[3])),
                    torch.empty(
                        (num_tokens, v_dim),
                        dtype=first_tensor.dtype,
                        device=first_tensor.device,
                    ),
                )

            jax_op.register_fake(_fake_gdn_epi)
            _shared_gdn_fp8_ops[cache_key] = jax_op

        if emit_fp8_epilogue:

            def _epi_op_impl(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
                new_pool, xq, xs = jax_op(*args)
                cast(torch.Tensor, args[3]).copy_(new_pool)
                return xq, xs

        else:

            def _epi_op_impl(*args: Any) -> torch.Tensor:
                new_pool, y_bf16 = jax_op(*args)
                cast(torch.Tensor, args[3]).copy_(new_pool)
                return y_bf16

        setattr(self, attr_name, _epi_op_impl)
        return _epi_op_impl

    def _get_pooled_gdn_fp8_op(
        self,
        *,
        eps: float,
        z_offset: int,
    ):
        return self._get_pooled_gdn_epi_op(
            eps=eps, z_offset=z_offset, emit_fp8_epilogue=True
        )

    def _get_pooled_gdn_bf16_op(
        self,
        *,
        eps: float,
        z_offset: int,
    ):
        return self._get_pooled_gdn_epi_op(
            eps=eps, z_offset=z_offset, emit_fp8_epilogue=False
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
        bf16_slot = getattr(self, "_tpu_gdn_bf16_epi_slot", None)
        if bf16_slot is not None and core_attn_out is bf16_slot[0]:
            output, _ = self.out_proj(core_attn_out)
            return output
        local_num_v_heads = self.num_v_heads // self.tp_size
        bf16_qkvz_dim = getattr(self, "_tpu_gdn_bf16_epi_qkvz_dim", 0)
        if (
            bf16_qkvz_dim > 0
            and isinstance(z, torch.Tensor)
            and z.ndim == 2
            and z.shape == (num_tokens, bf16_qkvz_dim)
        ):
            qkv_size = bf16_qkvz_dim - local_num_v_heads * self.head_v_dim
            z = z[:, qkv_size:].reshape(num_tokens, local_num_v_heads, self.head_v_dim)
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

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        kv_cache = self.kv_cache
        if self._has_active_pooled_pcp_state(kv_cache):
            assert kv_cache is not None
            attn_metadata = cast(
                "dict[str, _GdnAttentionMetadata]", get_forward_context().attn_metadata
            )[self.prefix]
            return self._forward_fused_pooled_pcp(
                hidden_states,
                kv_cache[0],
                attn_metadata,
            )

        mixed_qkv, z, b, a = self._project_inputs(hidden_states)
        return self.forward_projected(mixed_qkv, z, b, a)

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
            ba, _ = self.in_proj_ba(hidden_states)

            # Every checkpoint loader produces [q, k, v, z] and [b, a].
            qkv_size = self.tp_head_geometry.local_conv_dim(
                self.head_k_dim, self.head_v_dim
            )
            z_size = self.value_dim // self.tp_size
            b, a = ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
            num_tokens = hidden_states.size(0)
            bf16_op = getattr(self, "_gdn_pooled_bf16_op", None)
            bf16_qkvz_dim = getattr(self, "_tpu_gdn_bf16_epi_qkvz_dim", 0)
            if (
                bf16_op is not None
                and isinstance(num_tokens, int)
                and num_tokens >= 1024
                and num_tokens % 256 == 0
                and mixed_qkvz.ndim == 2
                and mixed_qkvz.shape == (num_tokens, bf16_qkvz_dim)
                and mixed_qkvz.dtype == torch.bfloat16
                and b.dtype == torch.bfloat16
                and a.dtype == torch.bfloat16
            ):
                # Touch num_tokens in FX at the same point as the split path so
                # Dynamo/split_module keeps an identical SymInt placeholder slot
                # across <1024 and >=1024 traces for shape_variants handover.
                mixed_qkvz = mixed_qkvz.reshape(num_tokens, bf16_qkvz_dim)
                return mixed_qkvz, mixed_qkvz, b, a
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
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
                if self._bm_kernel and ckpt_indices is not None:
                    ckpt_i32 = ckpt_indices.to(torch.int32)
                    ckpt_indices = torch.where(
                        ckpt_i32 >= 0,
                        self._bm_state_ids(ckpt_i32),
                        ckpt_i32,
                    )
                prefill_ckpt_offsets, prefill_ckpt_indices = (
                    self._prefill_ckpt_operands(attn_metadata)
                )
                slot_replay_meta = getattr(
                    attn_metadata, "mamba_slot_replay_meta", None
                )
                must_materialize = getattr(
                    attn_metadata, "mamba_must_materialize", None
                )
                extra_replay_args = (
                    (slot_replay_meta, must_materialize)
                    if slot_replay_meta is not None
                    else ()
                )
                fp8_slot = getattr(self, "_tpu_gdn_fp8_epi_slot", None)
                fp8_op = getattr(self, "_gdn_pooled_fp8_op", None)
                fp8_qkvz_dim = getattr(self, "_tpu_gdn_fp8_epi_qkvz_dim", 0)
                if (
                    fp8_slot is not None
                    and fp8_op is not None
                    and isinstance(num_tokens, int)
                    and num_tokens >= 1024
                    and num_tokens % 256 == 0
                    and z is mixed_qkv
                    and mixed_qkv.ndim == 2
                    and mixed_qkv.shape[1] == fp8_qkvz_dim
                    and mixed_qkv.dtype == torch.bfloat16
                    and b.dtype == torch.bfloat16
                    and a.dtype == torch.bfloat16
                ):
                    xq, xs = fp8_op(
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
                        slot_replay_meta,
                        must_materialize if slot_replay_meta is not None else None,
                        self.norm.weight,
                    )
                    fp8_slot[0] = (xq, xs)
                    try:
                        return self._apply_output_projection(xq, z, num_tokens)
                    finally:
                        fp8_slot[0] = None
                bf16_slot = getattr(self, "_tpu_gdn_bf16_epi_slot", None)
                bf16_op = getattr(self, "_gdn_pooled_bf16_op", None)
                bf16_qkvz_dim = getattr(self, "_tpu_gdn_bf16_epi_qkvz_dim", 0)
                if (
                    bf16_slot is not None
                    and bf16_op is not None
                    and isinstance(num_tokens, int)
                    and num_tokens >= 1024
                    and num_tokens % 256 == 0
                    and z is mixed_qkv
                    and mixed_qkv.ndim == 2
                    and mixed_qkv.shape[1] == bf16_qkvz_dim
                    and mixed_qkv.dtype == torch.bfloat16
                    and b.dtype == torch.bfloat16
                    and a.dtype == torch.bfloat16
                ):
                    y_bf16 = bf16_op(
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
                        slot_replay_meta,
                        must_materialize if slot_replay_meta is not None else None,
                        self.norm.weight,
                    )
                    bf16_slot[0] = y_bf16
                    try:
                        return self._apply_output_projection(y_bf16, z, num_tokens)
                    finally:
                        bf16_slot[0] = None
                if (
                    bf16_slot is not None
                    and bf16_qkvz_dim > 0
                    and z is mixed_qkv
                    and mixed_qkv.ndim == 2
                    and mixed_qkv.shape[1] == bf16_qkvz_dim
                ):
                    qkv_size = bf16_qkvz_dim - local_num_v_heads * self.head_v_dim
                    mixed_qkv = mixed_qkv[:, :qkv_size]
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
                    *extra_replay_args,
                )
                if core_attn_out.shape[0] != num_tokens:
                    raise RuntimeError("GDN op returned an incompatible output shape.")
            else:
                conv_state, recurrent_state = kv_cache
                bf16_qkvz_dim = getattr(self, "_tpu_gdn_bf16_epi_qkvz_dim", 0)
                if (
                    bf16_qkvz_dim > 0
                    and z is mixed_qkv
                    and mixed_qkv.ndim == 2
                    and mixed_qkv.shape[1] == bf16_qkvz_dim
                ):
                    qkv_size = bf16_qkvz_dim - local_num_v_heads * self.head_v_dim
                    mixed_qkv = mixed_qkv[:, :qkv_size]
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
                use_pcp_streaming = is_pcp_streaming_attention_metadata(attn_metadata)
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
