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
"""Model-owned Dual-Bank MLA adapter for GLM-Loop later cycles.

Provenance: query projection (``W_UK_T``), DCP query all-gather, output
projection (``W_UV``), empty-cache profile guard, and op-builder structure
adapted from ``PallasMLAttentionBackendImpl`` in
``src/vllm_torchtpu/layers/adapter/attention.py`` (at commit ``d5d5a0e59c``).
Changes from the shared impl:
* Aliases Cycle 0's processed ``W_UK_T``/``W_UV`` weights in
  ``process_weights_after_loading`` instead of re-reading ``kv_b_proj``.
* Dispatches read-only Bank A (Cycle 0 sparse prefix) + Bank B (causal SWA
  window with donated cache writeback) and merges them via LSE merge (with
  rank-0 window merge before DCP cross-rank combine).

Subclasses ``VllmTPUMLAAttention`` so ``KVCacheManager`` recognizes later-cycle
layers natively as ``MLAAttention`` (emitting ``SlidingWindowMLASpec`` and
validating HMA region non-aliasing via ``loop_source_layer_name``) while keeping
all Dual-Bank LSE merge and Pallas custom-op wiring contained inside
``models/glm_loop/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import jax
import torch
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.compilation import backends as vllm_compilation_backends
from vllm.model_executor.layers.attention.attention import get_attention_context

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_dcp_group
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.vllm_adapter import (
    pcp_streaming_jax_op,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackendImpl,
    sparse_mla_sc_gather_ring,
)
from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    all_gather_heads,
    all_gather_q_nope_pe_heads,
    merge_lse_partials_scatter_heads,
)
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.models.glm_loop.ops.dual_bank_mla import (
    dual_bank_prefix_read_lse,
    dual_bank_window_lse,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_torchtpu.kernels.mla.kv_cache_utils import SparseMLAKVCacheSpec

_DUAL_BANK_PREFIX_DCP_INPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # kv_cache_nope (Cycle 0 position shard)
    P(DCP_AXIS_NAME),  # kv_cache_rope (Cycle 0 position shard)
    P(),  # ql_nope (replicated across DCP)
    P(),  # q_pe (replicated across DCP)
    P(DCP_AXIS_NAME),  # local_topk_indices
    P(),  # block_tables
    P(),  # query_start_loc
    P(),  # request_distribution
)
_DUAL_BANK_PREFIX_DCP_OUTPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # partial prefix output
    P(DCP_AXIS_NAME),  # partial prefix lse
)


def merge_attn_lse_pair(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable log-sum-exp merge of two attention banks.

    Args:
      out_a: Bank A attention output ``[T, H, D]``.
      lse_a: Bank A per-(token, head) log-sum-exp ``[T, H]`` (``-inf`` for empty).
      out_b: Bank B attention output ``[T, H, D]``.
      lse_b: Bank B per-(token, head) log-sum-exp ``[T, H]`` (``-inf`` for empty).

    Returns:
      ``(merged_out, merged_lse)`` with ``merged_out`` in ``out_a.dtype`` and
      ``merged_lse`` in ``torch.float32``.
    """
    la = lse_a.to(torch.float32)
    lb = lse_b.to(torch.float32)
    finite_a = torch.isfinite(la)
    finite_b = torch.isfinite(lb)
    neg_inf = torch.full_like(la, float("-inf"))
    safe_la = torch.where(finite_a, la, neg_inf)
    safe_lb = torch.where(finite_b, lb, neg_inf)
    shift = torch.maximum(safe_la, safe_lb)
    valid = torch.isfinite(shift)
    safe_shift = torch.where(valid, shift, torch.zeros_like(shift))

    ea = torch.where(finite_a, torch.exp(safe_la - safe_shift), torch.zeros_like(la))
    eb = torch.where(finite_b, torch.exp(safe_lb - safe_shift), torch.zeros_like(lb))
    denom = ea + eb
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))

    wa = (ea / safe_denom).unsqueeze(-1)
    wb = (eb / safe_denom).unsqueeze(-1)
    clean_a = torch.where(
        finite_a.unsqueeze(-1),
        out_a.to(torch.float32),
        torch.zeros_like(out_a, dtype=torch.float32),
    )
    clean_b = torch.where(
        finite_b.unsqueeze(-1),
        out_b.to(torch.float32),
        torch.zeros_like(out_b, dtype=torch.float32),
    )
    merged = (wa * clean_a + wb * clean_b).to(out_a.dtype)
    merged_lse = torch.where(valid, safe_shift + torch.log(safe_denom), neg_inf)
    return merged, merged_lse


def merge_rank0_window_lse(
    dcp_rank: int | torch.Tensor,
    prefix_out: torch.Tensor,
    prefix_lse: torch.Tensor,
    window_out: torch.Tensor,
    window_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge the replicated window bank on DCP rank 0 before cross-rank combine.

    When ``dcp_rank`` is a Python ``int``, ranks != 0 skip the merge directly.
    When ``dcp_rank`` is a 0-d boolean device tensor (``is_rank0``), both ranks
    trace an identical graph by masking ``window_lse`` to ``-inf`` on non-zero
    ranks, keeping compiled graphs identical across DCP peers for precompile
    peer replay.
    """
    if isinstance(dcp_rank, torch.Tensor):
        neg_inf = torch.full_like(window_lse, float("-inf"))
        eff_window_lse = torch.where(dcp_rank, window_lse, neg_inf)
        return merge_attn_lse_pair(prefix_out, prefix_lse, window_out, eff_window_lse)
    if dcp_rank != 0:
        return prefix_out, prefix_lse
    return merge_attn_lse_pair(prefix_out, prefix_lse, window_out, window_lse)


@dataclass(frozen=True)
class _SourceMlaRef:
    """Non-``nn.Module`` holder for Cycle 0's attention core.

    Wrapping ``source_mla`` prevents PyTorch from registering it as a child
    submodule of Cycle 1's ``GlmLoopDualBankMLAAttention`` while avoiding raw
    ``__dict__`` side-channel writes.
    """

    mla: VllmTPUMLAAttention


class GlmLoopDualBankMLAAttention(VllmTPUMLAAttention):
    """Later-cycle MLA attention reading Bank A (Cycle 0) + Bank B (SWA)."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset()
    loop_source_layer_name: str
    loop_swa_window: int
    dcp_sharded: bool
    _source_mla_ref: _SourceMlaRef
    _dual_bank_prefix_op: Any
    _dual_bank_window_op: Any
    _dcp_is_rank0: torch.Tensor | None

    @property
    def source_mla(self) -> VllmTPUMLAAttention:
        return self._source_mla_ref.mla

    @classmethod
    def bind(
        cls,
        mla_attn: VllmTPUMLAAttention,
        *,
        source_mla: VllmTPUMLAAttention,
        window_size: int,
        swa_kv_cache: bool,
        dcp_sharded: bool,
    ) -> GlmLoopDualBankMLAAttention:
        """Retype a freshly constructed ``VllmTPUMLAAttention`` in place."""
        mla_attn.__class__ = cls
        bound = cast(GlmLoopDualBankMLAAttention, mla_attn)
        bound.loop_source_layer_name = source_mla.layer_name
        bound._source_mla_ref = _SourceMlaRef(source_mla)
        bound.loop_swa_window = window_size
        bound.sliding_window = window_size if swa_kv_cache else None
        bound.dcp_sharded = dcp_sharded
        bound._dual_bank_prefix_op = None
        bound._dual_bank_window_op = None
        bound.register_buffer("_dcp_is_rank0", None, persistent=False)
        return bound

    def _build_prefix_read_lse_op(self, dcp_size: int):
        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        source_layer = self.source_mla
        k_scale = None
        if source_layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = impl._get_kv_scales(source_layer)

        if dcp_size > 1:
            mesh = impl._dcp_mesh
            assert mesh is not None, (
                "DCP > 1 requires PallasMLAttentionBackendImpl._dcp_mesh."
            )
        else:
            mesh = vllm_context.mesh

        def core(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            topk_indices: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            nope_spec, rope_spec = cast(
                "tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]",
                source_layer.mla_kv_spec,
            )
            return dual_bank_prefix_read_lse(
                ql_nope,
                q_pe,
                kv_cache_nope,
                kv_cache_rope,
                topk_indices,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                nope_spec,
                rope_spec,
                sm_scale=self.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                dcp_size=dcp_size,
            )

        suffix = "dcp" if dcp_size > 1 else "single"
        op_name = (
            f"pallas::glm_loop_prefix_read_lse_{suffix}_"
            f"{self.layer_name.replace('.', '_')}"
        )
        if dcp_size > 1:
            op = pcp_streaming_jax_op(
                op_name,
                core,
                donate_argnums=None,
                mesh=mesh,
                input_partition_specs=_DUAL_BANK_PREFIX_DCP_INPUT_PARTITION_SPECS,
                output_partition_specs=_DUAL_BANK_PREFIX_DCP_OUTPUT_PARTITION_SPECS,
            )
        else:
            op = pallas.jax_op(op_name, core, donate_argnums=None)

        def _fake(kv_nope, kv_rope, ql_nope, *rest, **kwargs):
            del kv_nope, kv_rope, rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        op.register_fake(_fake)
        return op

    def _build_window_lse_op(self):
        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        window_size = int(self.loop_swa_window)
        k_scale = None
        if self.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = impl._get_kv_scales(self)

        def core(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            nope_spec, rope_spec = cast(
                "tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]",
                self.mla_kv_spec,
            )
            return dual_bank_window_lse(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_nope,
                kv_cache_rope,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                nope_spec,
                rope_spec,
                window_size=window_size,
                sm_scale=self.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
            )

        op_name = f"pallas::glm_loop_window_lse_{self.layer_name.replace('.', '_')}"
        op = pallas.jax_op(op_name, core, donate_argnums=(0, 1))

        def _fake(kv_nope, kv_rope, ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(kv_nope),
                torch.empty_like(kv_rope),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        op.register_fake(_fake)
        return op

    def process_weights_after_loading(self) -> None:
        source_mla = self.source_mla
        if PallasMLAttentionBackendImpl._is_turboquant(
            self
        ) or PallasMLAttentionBackendImpl._is_turboquant(source_mla):
            raise NotImplementedError(
                "GlmLoopDualBankMLAAttention does not support TurboQuant KV caches yet."
            )

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = impl.dcp_size
        if dcp_size > 1 and self.dcp_sharded:
            raise ValueError(
                "GlmLoopDualBankMLAAttention requires replicated Bank B KV cache "
                "(dcp_sharded=False) when dcp_size > 1."
            )

        # Cycle 0 processes weights first in module-tree order; reuse its
        # extracted W_UK_T / W_UV parameters so kv_b_proj is never read twice.
        self.W_UK_T = source_mla.W_UK_T
        self.W_UV = source_mla.W_UV
        for optional_attr in (
            "W_UK_T_scale",
            "W_UV_scale",
            "W_UK_T_dcp_qrep",
            "W_UK_T_dcp_qrep_scale",
        ):
            if hasattr(source_mla, optional_attr):
                setattr(self, optional_attr, getattr(source_mla, optional_attr))

        self._dual_bank_prefix_op = self._build_prefix_read_lse_op(dcp_size)
        self._dual_bank_window_op = self._build_window_lse_op()
        if dcp_size > 1:
            dcp_group = get_dcp_group()
            if dcp_group is None:
                raise RuntimeError(
                    f"dcp_size={dcp_size} requires an initialized DCP process group."
                )
            is_rank0 = int(dcp_group.rank_in_group) == 0
            self.register_buffer(
                "_dcp_is_rank0",
                torch.tensor(is_rank0, dtype=torch.bool, device=self.W_UK_T.device),
                persistent=False,
            )

    def _run_window_op(
        self,
        win_nope: torch.Tensor,
        win_rope: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        attn_metadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._dual_bank_window_op is not None
        new_nope, new_rope, window_out, window_lse = self._dual_bank_window_op(
            win_nope,
            win_rope,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
        win_nope.copy_(new_nope)
        win_rope.copy_(new_rope)
        return window_out, window_lse

    def _run_dual_bank_ops(
        self,
        *,
        shared_bank: bool,
        src_nope: torch.Tensor,
        src_rope: torch.Tensor,
        win_nope: torch.Tensor,
        win_rope: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        source_metadata: Any,
        attn_metadata: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._dual_bank_prefix_op is not None
        if shared_bank:
            window_out, window_lse = self._run_window_op(
                win_nope,
                win_rope,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                attn_metadata,
            )
            prefix_out, prefix_lse = self._dual_bank_prefix_op(
                src_nope,
                src_rope,
                ql_nope,
                q_pe,
                topk_indices,
                source_metadata.block_tables,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
            )
        else:
            prefix_out, prefix_lse = self._dual_bank_prefix_op(
                src_nope,
                src_rope,
                ql_nope,
                q_pe,
                topk_indices,
                source_metadata.block_tables,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
            )
            window_out, window_lse = self._run_window_op(
                win_nope,
                win_rope,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                attn_metadata,
            )
        return prefix_out, prefix_lse, window_out, window_lse

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        # During determine_available_memory / profile_run before KV caches are
        # bound, the layer holds its default empty tensor; match
        # PallasMLAttentionBackendImpl.forward's early return.
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            q_nope, _ = q
            if output is None:
                template = q_nope.flatten(1)[:, :1].expand(
                    -1, self.num_heads * self.v_head_dim
                )
                return torch.ones_like(template)
            output.fill_(1)
            return output

        topk_indices = kwargs.get("topk_indices")
        q_dcp_replicated = kwargs.get("q_dcp_replicated")
        assert topk_indices is not None, (
            "GlmLoopDualBankMLAAttention requires Cycle-0 topk_indices"
        )

        source_metadata, _, source_kv_cache, _ = get_attention_context(
            self.loop_source_layer_name
        )
        assert isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 2
        assert isinstance(source_kv_cache, (tuple, list)) and len(source_kv_cache) == 2

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = impl.dcp_size
        use_qrep = dcp_size > 1 and q_dcp_replicated is not None
        q_nope, q_pe = q_dcp_replicated if use_qrep else q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]

        # Project q_nope into latent space via W_UK_T (matching PallasMLA impl).
        q_nope_t = q_nope.transpose(0, 1)
        w_uk_t_raw = self.W_UK_T_dcp_qrep if use_qrep else self.W_UK_T
        assert w_uk_t_raw is not None
        w_uk_t_scale = (
            getattr(self, "W_UK_T_dcp_qrep_scale", None)
            if use_qrep
            else getattr(self, "W_UK_T_scale", None)
        )
        w_uk_t = (
            w_uk_t_raw.to(q_nope_t.dtype)
            if w_uk_t_raw.dtype != q_nope_t.dtype
            else w_uk_t_raw
        )
        ql_nope = torch.bmm(q_nope_t, w_uk_t)
        if w_uk_t_scale is not None:
            ql_nope = ql_nope * w_uk_t_scale
        ql_nope = ql_nope.transpose(0, 1).to(input_dtype)

        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )

        if self._dual_bank_prefix_op is None:
            self._dual_bank_prefix_op = self._build_prefix_read_lse_op(dcp_size)
        if self._dual_bank_window_op is None:
            self._dual_bank_window_op = self._build_window_lse_op()

        src_nope, src_rope = source_kv_cache
        win_nope, win_rope = kv_cache
        # If Bank B shares a backing tensor with Bank A (single-region fallback),
        # run the donated Bank B write before reading Bank A so XLA avoids
        # CopyInsertion clones.
        shared_bank = win_nope is src_nope

        if dcp_size > 1:
            if use_qrep:
                ql_nope_dcp, q_pe_dcp = ql_nope_flat, q_pe_flat
            elif (
                envs.TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER
                and ql_nope_flat.dtype == q_pe_flat.dtype
            ):
                ql_nope_dcp, q_pe_dcp = all_gather_q_nope_pe_heads(
                    ql_nope_flat,
                    q_pe_flat,
                    self.kv_lora_rank,
                    spans_pcp=False,
                )
            else:
                ql_nope_dcp = all_gather_heads(ql_nope_flat, spans_pcp=False)
                q_pe_dcp = all_gather_heads(q_pe_flat, spans_pcp=False)

            prefix_out, prefix_lse, window_out, window_lse = self._run_dual_bank_ops(
                shared_bank=shared_bank,
                src_nope=src_nope,
                src_rope=src_rope,
                win_nope=win_nope,
                win_rope=win_rope,
                ql_nope=ql_nope_dcp,
                q_pe=q_pe_dcp,
                kv_c_normed=kv_c_normed_flat,
                k_pe=k_pe_flat,
                topk_indices=topk_indices,
                source_metadata=source_metadata,
                attn_metadata=attn_metadata,
            )
            assert self._dcp_is_rank0 is not None, (
                "process_weights_after_loading() must initialize _dcp_is_rank0 "
                "when dcp_size > 1."
            )
            merged_partial, merged_lse = merge_rank0_window_lse(
                self._dcp_is_rank0,
                prefix_out,
                prefix_lse,
                window_out,
                window_lse,
            )
            outputs = merge_lse_partials_scatter_heads(
                merged_partial,
                merged_lse,
                is_backbone=vllm_compilation_backends.model_tag == "backbone",
                spans_pcp=False,
            )
        else:
            prefix_out, prefix_lse, window_out, window_lse = self._run_dual_bank_ops(
                shared_bank=shared_bank,
                src_nope=src_nope,
                src_rope=src_rope,
                win_nope=win_nope,
                win_rope=win_rope,
                ql_nope=ql_nope_flat,
                q_pe=q_pe_flat,
                kv_c_normed=kv_c_normed_flat,
                k_pe=k_pe_flat,
                topk_indices=topk_indices,
                source_metadata=source_metadata,
                attn_metadata=attn_metadata,
            )
            outputs, _ = merge_attn_lse_pair(
                prefix_out, prefix_lse, window_out, window_lse
            )

        outputs_t = outputs.reshape(-1, self.num_heads, self.kv_lora_rank).transpose(
            0, 1
        )
        w_uv = (
            self.W_UV.to(outputs_t.dtype)
            if self.W_UV.dtype != outputs_t.dtype
            else self.W_UV
        )
        out_proj = torch.bmm(outputs_t, w_uv)
        if hasattr(self, "W_UV_scale"):
            out_proj = out_proj * self.W_UV_scale
        result = (
            out_proj.transpose(0, 1)
            .to(input_dtype)
            .reshape(-1, self.num_heads * self.v_head_dim)
        )
        if output is not None and result is not output:
            output.copy_(result)
        return result
