# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The attention backend of MiMo-V2-Flash's layers (see README.md).

MiMo's V heads (128) are narrower than its Q/K heads (192), and its
sliding-window layers carry attention sinks. MiMoV2FlashAttentionBackend is the
FLASH_ATTN backend (PallasAttentionBackend) with both:

- a narrower V is zero-padded to the K width before the kernel and the padding
  is sliced off its output, so K and V share one page layout;
- the layers run this directory's RPA v3, which takes the sinks
  (kernels/rpa_v3_sinks.py, through adapter/attention_interface.py).

`flash_attn_backend()` hands it to MiMo's layers while model.py builds them.
"""

import contextlib
import math
from collections.abc import Iterator

import jax
import torch
from torch_tpu._internal.pallas import pallas as pallas_impl
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

import vllm_torchtpu.kernels.experimental.batched_rpa.wrapper as rpa_batched_wrapper
from vllm_torchtpu.block_major_pool import kernel_view
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    _reshape_packed_kv_cache,
)
from vllm_torchtpu.layers.core.attention_interface import uses_seq_along_lane_kv_page
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.mimo_v2_flash.adapter.attention_interface import (
    attention,
)
from vllm_torchtpu.models.mimo_v2_flash.kernels.rpa_v3_sinks import (
    ragged_paged_attention,
)
from vllm_torchtpu.tpu_info import get_chip_version

# Copied unchanged from vllm_torchtpu/layers/adapter/attention.py at 498a0df735,
# so that they call this directory's `attention` and `ragged_paged_attention`.


def _pallas_rpa_kernel_impl(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    skip_kv_update: bool,
    rpa_func,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    shard: bool = True,
    kv_block_cap: int | None = None,
    use_causal_mask: bool = True,
    kv_layout: batched_rpa_configs.KVLayout | None = None,
    block_major: bool = False,
    subpage_split: int = 1,
    chunk_prefill_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    pool_shape = kv_cache.shape
    # Fold the block-major pool's `(num_blocks, rows_per_block, *page)` layout so
    # the kernel indexes flat kernel blocks along dim 0. Both reshapes compile to
    # zero-copy bitcasts on the donated buffer, preserving in-place updates.
    if block_major:
        kv_cache = kernel_view(kv_cache)
    packed_pool_shape = None
    if kv_cache.ndim == 4:
        if uses_seq_along_lane_kv_page(kv_layout, query.shape[2]):
            native_shape = rpa_batched_wrapper.get_kv_cache_shape(
                total_num_pages=1,
                page_size=pool_shape[3],
                actual_num_kv_heads=key.shape[1],
                actual_head_dim=query.shape[2],
                kv_dtype=kv_cache.dtype,
                kv_layout=batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
                chip_version=get_chip_version(),
            )
        else:
            native_shape = PallasAttentionBackend.get_kv_cache_shape(
                1,
                pool_shape[1],
                key.shape[1],
                query.shape[2],
                pallas_impl.JAX_TO_TORCH_DTYPE_MAP[kv_cache.dtype],
            )
        native_page_elements = math.prod(native_shape[1:])
        # A padded pool page can span several of this layer's native pages.
        pages_per_pool_page = math.prod(pool_shape[1:]) // native_page_elements
        packing = native_shape[3]
        packed_pool_shape = (pool_shape[0], pool_shape[1], 1, packing, pool_shape[3])
        kv_cache = _reshape_packed_kv_cache(
            kv_cache.reshape(packed_pool_shape),
            (pool_shape[0] * pages_per_pool_page, *native_shape[1:]),
        )
        # A `KernelBlockTable` already holds `subpage_split` ids per pool page,
        # so only the remaining factor is applied here.
        assert pages_per_pool_page % subpage_split == 0, (
            f"pool page holds {pages_per_pool_page} native pages, not a "
            f"multiple of subpage_split ({subpage_split})"
        )
        table_scale = pages_per_pool_page // subpage_split
        if table_scale > 1:
            block_tables = block_tables * table_scale
    metadata = AttentionMetadata(
        # NOTE: vLLM applies RoPE before attention,
        # so input_positions is not consumed here.
        input_positions=None,
        block_tables=block_tables,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=request_distribution,
    )
    new_kv_cache, outputs = attention(
        kv_cache,
        query,
        key,
        value,
        metadata,
        mesh,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        sinks=sinks,
        attention_chunk_size=sliding_window,
        skip_kv_update=skip_kv_update,
        rpa_func=rpa_func,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        shard=shard,
        kv_block_cap=kv_block_cap,
        use_causal_mask=use_causal_mask,
        kv_layout=kv_layout,
        chunk_prefill_size=chunk_prefill_size,
    )
    if len(pool_shape) == 4:
        # A 4-D pool is never block-major, so the ndim == 4 branch set this.
        assert packed_pool_shape is not None
        new_kv_cache = _reshape_packed_kv_cache(
            new_kv_cache, packed_pool_shape
        ).reshape(pool_shape)
    if block_major:
        new_kv_cache = new_kv_cache.reshape(pool_shape)
    return new_kv_cache, outputs


def _pallas_rpa_kernel_default(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    skip_kv_update: bool,
    use_causal_mask: bool = True,
    block_major: bool = False,
    chunk_prefill_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Default Pallas RPA kernel entry — used by `PallasAttentionBackendImpl`.

    Full signature (not `*args, **kwargs`) is required so `pallas.jax_op` can
    introspect argument types via `_verify_signature`.
    """
    return _pallas_rpa_kernel_impl(
        kv_cache,
        query,
        key,
        value,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sinks,
        q_scale,
        k_scale,
        v_scale,
        mesh=mesh,
        sliding_window=sliding_window,
        skip_kv_update=skip_kv_update,
        rpa_func=ragged_paged_attention,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        use_causal_mask=use_causal_mask,
        block_major=block_major,
        chunk_prefill_size=chunk_prefill_size,
    )


class MiMoV2FlashAttentionBackendImpl(PallasAttentionBackendImpl):
    """PallasAttentionBackendImpl on this directory's RPA v3, with a V head
    narrower than K."""

    _kernel_entry = staticmethod(_pallas_rpa_kernel_default)
    # Own op names and registry keys: the kernel-op registry is shared by every
    # Pallas attention layer in the process.
    _kernel_op_prefix = "pallas::rpa_kernel_mimo_v2_flash"

    def _v_head_size(
        self, value: torch.Tensor | None, output: torch.Tensor | None
    ) -> int:
        """V's head width, from the tensors vLLM passes: value is
        [tokens, num_kv_heads, head_size_v] (or flattened), output
        [tokens, num_heads, head_size_v] (or flattened). A KV-sharing layer
        gets no value."""
        if value is not None:
            if value.dim() == 3:
                return value.shape[-1]
            return value.shape[-1] // self.num_kv_heads
        if output is not None:
            if output.dim() == 3:
                return output.shape[-1]
            return output.shape[-1] // self.num_heads
        return self.head_size

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """PallasAttentionBackendImpl.forward, returning V's own head width:
        output is [num_tokens, num_heads, head_size_v] (or flattened)."""
        if (
            kv_cache.numel() == 0
            or output_scale is not None
            or output_block_scale is not None
        ):
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        head_size_v = self._v_head_size(value, output)
        if head_size_v > self.head_size:
            raise NotImplementedError(
                f"head_size_v ({head_size_v}) > head_size ({self.head_size}) is "
                "not supported by the Pallas attention backend."
            )
        if head_size_v == self.head_size:
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output
            )
        if self.dcp_world_size > 1:
            raise NotImplementedError(
                "head_size_v != head_size is not supported with DCP."
            )
        # A V head narrower than K's is zero-padded to head_size: K and V then
        # share the kernel's page layout, and the output's padded columns are
        # zero and sliced off below. A KV-sharing layer gets no value; the
        # parent then fills K and V with zeros of head_size.
        if value is not None:
            value = torch.nn.functional.pad(
                value.view(value.shape[0], self.num_kv_heads, head_size_v),
                (0, self.head_size - head_size_v),
            )
        outputs = super().forward(layer, query, key, value, kv_cache, attn_metadata)
        q_len = query.shape[0]
        outputs = outputs.reshape(q_len, self.num_heads, self.head_size)
        outputs = outputs[..., :head_size_v]
        if query.dim() == 2:
            outputs = outputs.reshape(q_len, self.num_heads * head_size_v)
        if output is not None:
            output.copy_(outputs)
        return outputs


class MiMoV2FlashAttentionBackend(PallasAttentionBackend):
    """FLASH_ATTN for MiMo-V2-Flash's layers: MiMoV2FlashAttentionBackendImpl."""

    @staticmethod
    def get_impl_cls() -> type[MiMoV2FlashAttentionBackendImpl]:
        return MiMoV2FlashAttentionBackendImpl

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        # A narrower V is zero-padded to head_size in the layer-major paths
        # (see MiMoV2FlashAttentionBackendImpl.forward), so K and V share one page.
        return head_size_v <= head_size


_BACKEND = f"{__name__}.{MiMoV2FlashAttentionBackend.__qualname__}"


@contextlib.contextmanager
def flash_attn_backend() -> Iterator[None]:
    """Resolve FLASH_ATTN to MiMoV2FlashAttentionBackend inside the block.

    vLLM's MiMoV2Attention resolves the selected backend (FLASH_ATTN, see
    config.py) when it builds a layer whose V is narrower than K, and passes
    the class to that layer; every MiMo-V2-Flash layer is one, so none goes
    through vLLM's cached backend selector. On exit FLASH_ATTN resolves to
    PallasAttentionBackend again, for every other model in the process.
    """
    flash_attn = AttentionBackendEnum.FLASH_ATTN
    previous = flash_attn.get_path() if flash_attn.is_overridden() else None
    register_backend(flash_attn, _BACKEND)
    try:
        yield
    finally:
        if previous is None:
            flash_attn.clear_override()
        else:
            register_backend(flash_attn, previous)
