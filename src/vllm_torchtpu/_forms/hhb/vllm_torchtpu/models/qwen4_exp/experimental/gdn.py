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
# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/gdn.py at
# 2f99bc40ddc0d821f9799d23049ca6223e52bf6a.
#   Owned by models/qwen4_exp from this copy on.

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.utils import get_mesh_shape_product

from . import envs
from .kernels.gdn_input import (
    compact_qkv_input,
    supports_compact_qkv,
)
from .kernels.gdn_v3.input_layout import (
    Conv1DInput,
    QKVColumns,
)
from .ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
)

_MODEL_AXIS = "model"


def prepare_gdn_input(
    qkv: jax.Array,
    request_capacity: int,
    mesh: jax.sharding.Mesh,
    qkv_cols: int | None = None,
) -> jax.Array | Conv1DInput | QKVColumns:
    """Prepare chunked Qwen inputs without branching on device metadata.

    Buckets with at most one token per request slot keep the original input.
    Larger eligible buckets cover prefill/mixed work. This is a shape policy,
    not a claim that every row is live: padded decode buckets can also qualify.

    With ``VLLM_TPU_GDN_PREFILL_BF16_QKV_2D``, prefill buckets stream raw BF16
    rows straight into the kernel; ``qkv_cols`` (``VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ``)
    passes the full ``qkvz`` projection as ``QKVColumns`` so no HBM slice copy
    is made.
    """
    if qkv_cols is not None and qkv.shape[-1] != qkv_cols:
        if (
            envs.VLLM_TPU_GDN_PREFILL_BF16_QKV_2D
            and qkv.shape[0] > request_capacity
            and qkv.dtype == jnp.bfloat16
            and qkv.shape[0] % 16 == 0
        ):
            return QKVColumns(qkv, qkv_cols)
        qkv = qkv[:, :qkv_cols]
    tokens, width = qkv.shape
    local_width = width // get_mesh_shape_product(mesh, _MODEL_AXIS)
    if (
        (
            (envs.VLLM_TPU_GDN_PREFILL_RAW_QKV and envs.TPU_GDN_RAW_QKV)
            or envs.VLLM_TPU_GDN_PREFILL_BF16_QKV_2D
        )
        and qkv.dtype == jnp.bfloat16
        and tokens % 16 == 0
    ):
        # The kernel reads the BF16 rows directly (fused_conv1d_gdn raw path).
        return qkv
    if tokens <= request_capacity or not supports_compact_qkv(
        (tokens, local_width), qkv.dtype
    ):
        return qkv
    values = jax.shard_map(
        compact_qkv_input,
        mesh=mesh,
        in_specs=P(None, _MODEL_AXIS),
        out_specs=P(None, None, _MODEL_AXIS),
        check_vma=False,
    )(qkv)
    return Conv1DInput(values, qkv.dtype)


class Qwen4ExpGatedDeltaNetAttention(VllmGatedDeltaNetAttention):
    """Qwen input preparation with the shared GDN operator and state handling."""

    pooled_qkvz_input = True
    window_log_supported = True

    def _prepare_pooled_gdn_input(
        self,
        mixed_qkv: jax.Array,
        seq_lens: jax.Array,
        mesh: jax.sharding.Mesh,
    ) -> jax.Array | Conv1DInput | QKVColumns:
        # Speculative verify windows hold up to num_spec + 1 tokens per
        # request; keep them on the ordinary windowed-input layout, as the
        # shared GDN operator runs them for every other hybrid model.
        qkv_cols = self.tp_head_geometry.local_conv_dim(
            self.head_k_dim, self.head_v_dim
        )
        return prepare_gdn_input(
            mixed_qkv,
            seq_lens.shape[0] * (self.num_spec + 1),
            mesh,
            qkv_cols=qkv_cols if self._pooled_pass_qkvz else None,
        )
