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
"""ExportableTextOnlyLLM adapter for Qwen4Exp (Qwen3.8-Flash-Next) in vllm-torchtpu.

Reuses Qwen4Exp's live vllm-torchtpu model, whole-step megakernel (`L=45`),
prefill layers (`model_sp` / `model_rp` / `model`), and MTP draft megakernel
directly—no duplicated model or kernel code—while bridging vLLM's unified pool
and host-prepared metadata onto the TPU Serving Artifact Contract v1:

- Two target state pools: paged `qsa_pool` (`num_blocks`) and recurrent
  `state_pool` (`num_state_slots`), plus one paged `mtp_pool` (`num_blocks`)
  when MTP speculative decoding is enabled.
- In-graph `ngram_context` persisted inside `state_pool`'s PLE spare row,
  including per-verify-token checkpoints for speculative rollback.
- Small uniform verify buckets (`B <= 64`, `B % 4 == 0`) composed via
  `case_compose.compose_by_selector` between the layer-by-layer fallback and
  the `Qwen38WholeStep` megakernel fast path.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

from vllm_torchtpu.experimental.export import (
    api,
    qwen4_exp_pool,
    sampling,
    tpu_lowering,
    universal_adapter,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

# Verified TPU7x XLA / libtpu flags matching the AgentX c8 baseline.
QWEN4_EXP_COMPILE_ENV: dict[str, bool] = {
    "xla_tpu_enable_sparse_core_collective_offload_all_reduce": False,
    "xla_tpu_control_large_2nd_minor_layout_for_x16": False,
    "xla_tpu_mxu_latency_balancing_use_sequence_dependencies": True,
    "xla_tpu_sink_dma_done": True,
}

QWEN4_EXP_LIBTPU_INIT_ARGS: tuple[str, ...] = (
    "--xla_tpu_use_dynamic_smem_negotiation=true",
    "--xla_tpu_dvfs_p_state=7",
    "--xla_tpu_use_enhanced_launch_barrier=true",
    "--xla_enable_async_all_gather=true",
    "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true",
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
)

# Default megakernel knobs matching the AgentX c8 baseline (can be overridden via env).
_DEFAULT_MK_ENV: dict[str, str] = {
    "VLLM_TPU_MEGAKERNEL": (
        "whole=1,wholeshard=1,wholeunion=1,wholeloop=1,wholerows=32,"
        "wholecap=262144,wholekeylanes=128,wholekeyslots=auto,wholephys=1,"
        "mtp=1,mtpgreedy=1"
    ),
    "VLLM_TPU_MK_WHOLE_L45": "1",
    "VLLM_TPU_MK_WHOLE_L47": "1",
    "VLLM_TPU_MK_EXPERT_COPIES": "21",
    "VLLM_TPU_MK_HC_FP8": "1",
    "VLLM_TPU_MK_STACKED_QSA_WRITES": "1",
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": "1",
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": "1",
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": "1",
    "VLLM_TPU_MK_QSA_XMERGE": "1",
    "VLLM_TPU_MK_QSA_UNION_SPLIT": "4",
    "VLLM_TPU_MK_QSA_THR_FAST": "t",
    "VLLM_TPU_MK_QSEL_ASYNC": "1",
    "VLLM_TPU_MK_SCATTER_DEEP": "1",
    "VLLM_TPU_MK_AR_HIER_SMALL": "1",
    "VLLM_TPU_MK_BUCKET_TUNE": "1",
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE": "1",
    "VLLM_TPU_MK_DRAFT": "1",
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": "1",
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": "1",
}

_WHOLESTEP_MAX_ROWS = 64
_T_VERIFY = 4


def is_qwen4_exp_model(model: Any) -> bool:
    """True when ``model`` is Qwen4Exp's experimental causal LM."""
    return type(model).__name__ in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    )


def apply_default_mk_env() -> None:
    """Populates baseline Qwen3.8-Flash megakernel env defaults if unset."""
    for k, v in _DEFAULT_MK_ENV.items():
        os.environ.setdefault(k, v)


def _valid_tokens(
    query_start_loc: torch.Tensor, req_dist: torch.Tensor
) -> torch.Tensor:
    """Reads ``query_start_loc[req_dist[2]]`` without triggering ``local_scalar_dense``."""
    qsl = query_start_loc.to(torch.int32)
    num_seqs = req_dist[2].to(torch.int32).clamp(0, qsl.shape[0] - 1)
    qsl_idx = torch.arange(qsl.shape[0], device=qsl.device, dtype=torch.int32)
    return (qsl * (qsl_idx == num_seqs).to(torch.int32)).sum()


class _ForwardBranchProxy:
    """Thin proxy presenting an alternate ``forward`` method to ``tpu_lowering``."""

    def __init__(
        self,
        owner: Qwen4ExpExportableLLM,
        fn: Callable[..., tuple[Sequence[Any], ...]],
    ) -> None:
        self._owner = owner
        self._fn = fn

    @property
    def export_config(self) -> api.TextOnlyLLMExportConfig:
        return self._owner.export_config

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Sequence[Any], ...]:
        return self._fn(*args, **kwargs)


class Qwen4ExpExportableLLM:
    """Implements ``ExportableTextOnlyLLM`` for ``Qwen4ExpForCausalLM``."""

    def __init__(
        self,
        model: nn.Module,
        export_config: api.TextOnlyLLMExportConfig,
        vllm_config: Any,
        *,
        enable_megakernel: bool = True,
    ) -> None:
        self._model = model
        self._export_config = export_config
        self._vllm_config = vllm_config
        self._enable_megakernel = enable_megakernel
        self._pallas_interpret = False

        backbone = getattr(model, "model", model)
        layers = list(getattr(backbone, "layers", ()))
        self._qsa_layer_ids = [
            i
            for i, ly in enumerate(layers)
            if getattr(ly, "layer_type", "") == "full_attention"
        ]
        self._gdn_layer_ids = [
            i
            for i, ly in enumerate(layers)
            if getattr(ly, "layer_type", "") == "linear_attention"
        ]
        self._ple_layer_ids = [
            i for i, ly in enumerate(layers) if getattr(ly, "ple", None) is not None
        ]
        self._hc_count = int(getattr(backbone, "hc_count", 4))
        self._layout = qwen4_exp_pool.Qwen4ExpPoolLayout(
            block_tokens=export_config.block_size,
            n_qsa=len(self._qsa_layer_ids),
            n_gdn=len(self._gdn_layer_ids),
        )
        self._mtp_draft = getattr(model, universal_adapter.MTP_DRAFT_ATTR, None)
        self._has_mtp = (
            export_config.speculative_config is not None
            and export_config.speculative_config.get("method") == "mtp"
            and self._mtp_draft is not None
        )
        if self._has_mtp:
            backbone.emit_mtp_hidden = True

        self._segments: nn.Module | None = None
        self._whole: nn.Module | None = None
        self._mk_draft: Any = None
        self._mesh: Any = None
        self._weight_aliases: dict[str, str] = {}
        if enable_megakernel and len(layers) == 48:
            self._maybe_attach_megakernel()

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def vllm_config(self) -> Any:
        return self._vllm_config

    @property
    def pallas_interpret(self) -> bool:
        return self._pallas_interpret

    @property
    def export_config(self) -> api.TextOnlyLLMExportConfig:
        return self._export_config

    # ------------------------------------------------------------------ megakernel setup
    def _maybe_attach_megakernel(self) -> None:
        """Attaches Qwen38Segments (head 0..2), Qwen38WholeStep (L=45), and Qwen38Draft."""
        apply_default_mk_env()
        try:
            import jax
            import numpy as np
            from jax.sharding import Mesh

            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38 import (
                qwen38_geometry,
            )
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_driver import (
                Qwen38Segments,
            )
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_wholestep import (
                Qwen38WholeStep,
            )
        except Exception:
            logger.warning(
                "Qwen4Exp megakernel attachment skipped due to import/init error",
                exc_info=True,
            )
            return

        tp = self._export_config.tensor_parallel_size
        devices = jax.devices()
        if len(devices) < tp:
            return
        self._mesh = Mesh(np.array(devices[:tp]), ("model",))
        cfg = self._vllm_config.model_config.hf_text_config
        g = qwen38_geometry(cfg, tp=tp)
        mk_buckets = tuple(
            b
            for b in self._export_config.token_buckets
            if 0 < b <= _WHOLESTEP_MAX_ROWS and b % _T_VERIFY == 0
        )
        if not mk_buckets:
            return

        max_groups = self._export_config.max_model_len // qwen4_exp_pool.COMPRESS_RATIO
        budget = int(getattr(cfg, "index_topk", 2048))
        self._segments = Qwen38Segments(
            self._model,
            g,
            self._mesh,
            mk_buckets,
            head_only=True,
            hold="buffer",
        )
        self._whole = Qwen38WholeStep(
            self._model,
            g,
            self._mesh,
            mk_buckets,
            budget=budget,
            max_groups=max_groups,
            write=True,
            tag="whole_export",
            hold="buffer",
        )
        # Register as submodules so checkpoint.local_tensors / abstract_params pick up
        # all packed megakernel operands automatically.
        self._model._export_mk_segments = self._segments
        self._model._export_mk_whole = self._whole

        if self._has_mtp and self._mtp_draft is not None:
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_draft import (
                MkDraft,
            )
            from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_gdn_state import (
                Qwen38GdnPoolLayout,
            )

            mtp_attn = self._mtp_draft.model.layers[0].self_attn
            mtp_attn.main_cache_name = mtp_attn.prefix
            mtp_attn.compressed_cache_name = mtp_attn.prefix + ".compressed_k"
            dummy_pool = torch.empty(
                (2, qwen4_exp_pool.KB, *qwen4_exp_pool.ROW_SHAPE),
                dtype=torch.float8_e4m3fn,
                device=mtp_attn.k_norm.weight.device,
            )
            norm_eps = float(mtp_attn.q_norm.variance_epsilon)
            rotary_dim = int(getattr(mtp_attn, "rotary_dim", 64))
            self._mk_draft = MkDraft(
                self._mtp_draft,
                g,
                self._mesh,
                Qwen38GdnPoolLayout.from_pool(dummy_pool),
                dummy_pool,
                budget=budget,
                max_groups=max_groups,
                norm_eps=norm_eps,
                rotary_dim=rotary_dim,
            )
            self._mtp_draft.model.mk_draft = self._mk_draft

    # ------------------------------------------------------------------ contract metadata
    def compile_env(self) -> dict[str, bool]:
        return dict(QWEN4_EXP_COMPILE_ENV)

    def libtpu_init_args(self) -> tuple[str, ...]:
        return QWEN4_EXP_LIBTPU_INIT_ARGS

    def device_assignment(self) -> list[int] | None:
        if self._mesh is None:
            return None
        return [int(d.id) for d in self._mesh.devices.flat]

    def req_dist_len(self) -> int:
        return 6

    def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
        cfg = self._export_config
        extras: list[tuple[str, tuple[int, ...]]] = [
            ("mamba_state_indices", (cfg.max_num_seqs,)),
        ]
        if cfg.recurrent_window > 1:
            extras += [
                ("mamba_ckpt_indices", (cfg.max_num_seqs, cfg.recurrent_window)),
                ("mamba_slot_read_offsets", (cfg.num_state_slots,)),
            ]
        return extras

    def forward_extra_outputs(self) -> list[tuple[str, int]]:
        if not self._has_mtp:
            return []
        return [("aux_hidden_states", self._hc_count * self._export_config.hidden_size)]

    def drafter_intermediates(self) -> tuple[str, ...]:
        if self._has_mtp:
            return ("aux_hidden_states",)
        return ("hidden_states",)

    def abstract_params(self) -> Mapping[str, api.ShapeDtypeStruct]:
        """All model, megakernel, and MTP parameters/buffers deduplicated by storage id."""
        seen_ids: dict[int, str] = {}
        self._weight_aliases = {}
        out: dict[str, api.ShapeDtypeStruct] = {}

        tp = self._export_config.tensor_parallel_size

        def _add(name: str, tensor: torch.Tensor) -> None:
            if tensor.is_meta:
                return
            tid = id(tensor)
            if tid in seen_ids:
                # Aliased tensor (e.g. routed experts shared between layer path and
                # megakernel): keep one slot in HBM / serving_checkpoint and rebind
                # the alias to the same traced placeholder during lowering.
                self._weight_aliases[name] = seen_ids[tid]
                return
            seen_ids[tid] = name
            shape = tuple(int(d) for d in tensor.shape)
            # Shard every non-scalar tensor along axis 0 across the TP mesh so
            # checkpoint saving/loading preserves each rank's exact local shard
            # (megakernel packed weights, PLE tables, per-rank index buffers,
            # TP-sharded parameters) without broadcasting rank 0 over ranks 1..tp-1.
            sharding: list[str | None] | None = None
            if tp > 1 and shape:
                sharding = ["model", *([None] * (len(shape) - 1))]
            out[name] = api.ShapeDtypeStruct(
                shape,
                tpu_lowering.dtype_name(tensor.dtype),
                sharding=sharding,
            )

        for name, param in self._model.named_parameters():
            if not name.startswith("_mtp_draft."):
                _add(name, param)
        for name, buf in self._model.named_buffers():
            if not name.startswith("_mtp_draft."):
                _add(name, buf)
        for name, tensor in universal_adapter.mtp_draft_tensors(self._model).items():
            _add(name, tensor)
        return out

    def _expand_aliases(self, weights: Mapping[str, Any]) -> dict[str, Any]:
        if not self._weight_aliases:
            return dict(weights)
        expanded = dict(weights)
        for alias, canon in self._weight_aliases.items():
            if canon in weights:
                expanded[alias] = weights[canon]
        return expanded

    def abstract_states(self) -> list[api.ShapeDtypeStruct]:
        """Paged ``qsa_pool`` and recurrent ``state_pool`` per TP rank."""
        cfg = self._export_config
        sharding = [None, "model", None, None, None, None]
        return [
            api.ShapeDtypeStruct(
                self._layout.qsa_shape(cfg.num_blocks),
                "f8E4M3FN",
                sharding=sharding,
            ),
            api.ShapeDtypeStruct(
                self._layout.state_shape(cfg.num_state_slots),
                "f8E4M3FN",
                sharding=sharding,
            ),
        ]

    def mtp_abstract_states(self) -> list[api.ShapeDtypeStruct]:
        """Single paged ``mtp_pool`` holding MTP main KV, compressed K, and ring."""
        cfg = self._export_config
        return [
            api.ShapeDtypeStruct(
                self._layout.mtp_shape(cfg.num_blocks),
                "f8E4M3FN",
                sharding=[None, "model", None, None, None, None],
            )
        ]

    # ------------------------------------------------------------------ case composition
    def forward_case_variants(
        self, bucket_size: int
    ) -> tuple[Callable[..., torch.Tensor], list[Any]] | None:
        """Composes ``[layer_fallback, megakernel]`` for small verify buckets."""
        if (
            self._whole is None
            or self._segments is None
            or bucket_size > _WHOLESTEP_MAX_ROWS
            or bucket_size % _T_VERIFY != 0
            or self._export_config.recurrent_window < _T_VERIFY
        ):
            return None
        max_cap = self._export_config.max_model_len

        def _selector(
            _input_ids: torch.Tensor,
            _positions: torch.Tensor,
            kv_lens: torch.Tensor,
            _block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            _req_dist: torch.Tensor,
        ) -> torch.Tensor:
            return qwen4_exp_pool.wholestep_eligible(
                query_start_loc,
                kv_lens,
                bucket_size=bucket_size,
                max_cap=max_cap,
                t_verify=_T_VERIFY,
            )

        return (
            _selector,
            [
                _ForwardBranchProxy(self, self._forward_layers),
                _ForwardBranchProxy(self, self._forward_megakernel),
            ],
        )

    # ------------------------------------------------------------------ forward helpers
    def _build_attn_metadata(
        self,
        *,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        req_dist: torch.Tensor,
        mamba_state_indices: torch.Tensor,
        mamba_ckpt_indices: torch.Tensor | None,
        mamba_slot_read_offsets: torch.Tensor | None,
    ) -> dict[str, AttentionMetadata]:
        cfg = self._export_config
        pages_per_seq = max(
            1, (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size
        )
        bt_2d = block_tables.reshape(cfg.max_num_seqs, pages_per_seq)
        attn_rd = req_dist[:3]
        mamba_rd = req_dist[3:6]
        qsl = query_start_loc.to(torch.int32)
        q_lens = qsl[1:] - qsl[:-1]
        # rvllm passes context length before this step in kv_lens; vLLM attention/GDN
        # metadata expects total seq_lens = context_len + query_len.
        seq_lens = kv_lens.to(torch.int32) + q_lens
        # Expand per-slot read offsets [num_state_slots] so indexing by physical
        # GDN manager block (slot * slot_mb + l) or PLE block (slot * slot_kb + off)
        # resolves back to mamba_slot_read_offsets[slot].
        gdn_read_offsets = (
            mamba_slot_read_offsets.to(torch.int32)
            .unsqueeze(1)
            .expand(-1, self._layout.slot_mb)
            .reshape(-1)
            if mamba_slot_read_offsets is not None
            else None
        )
        ple_read_offsets = (
            mamba_slot_read_offsets.to(torch.int32)
            .unsqueeze(1)
            .expand(-1, self._layout.slot_kb)
            .reshape(-1)
            if mamba_slot_read_offsets is not None
            else None
        )

        backbone = self._model.model
        layers = list(backbone.layers)
        md: dict[str, AttentionMetadata] = {}

        for o, idx in enumerate(self._qsa_layer_ids):
            attn = layers[idx].self_attn
            md[attn.prefix + ".raw_ring"] = AttentionMetadata(
                block_tables=self._layout.ring_ids(mamba_state_indices, o).reshape(-1),
            )
            md[attn.main_cache_name] = AttentionMetadata(
                block_tables=self._layout.main_table(bt_2d, o).reshape(-1),
            )
            md[attn.compressed_cache_name] = AttentionMetadata(
                block_tables=self._layout.comp_table(bt_2d, o).reshape(-1),
            )

        for l_idx, idx in enumerate(self._gdn_layer_ids):
            gdn = layers[idx].linear_attn
            gdn_si = self._layout.gdn_state_blocks(mamba_state_indices, l_idx)
            gdn_ck = (
                self._layout.gdn_state_blocks(mamba_ckpt_indices, l_idx)
                if mamba_ckpt_indices is not None
                else None
            )
            md[gdn.prefix] = AttentionMetadata(
                query_start_loc=qsl,
                seq_lens=seq_lens,
                request_distribution=attn_rd,
                mamba_request_distribution=mamba_rd,
                mamba_state_indices=gdn_si,
                mamba_ckpt_indices=gdn_ck,
                mamba_slot_read_offsets=gdn_read_offsets,
            )

        for idx in self._ple_layer_ids:
            ple = layers[idx].ple
            ple_si = self._layout.ple_block_ids(mamba_state_indices)
            md[ple.prefix] = AttentionMetadata(
                query_start_loc=qsl,
                seq_lens=seq_lens,
                request_distribution=attn_rd,
                mamba_request_distribution=mamba_rd,
                mamba_state_indices=ple_si,
                mamba_slot_read_offsets=ple_read_offsets,
            )

        return md

    def _bind_pools_for_layers(
        self, qsa_pool_view: torch.Tensor, state_pool_view: torch.Tensor
    ) -> None:
        backbone = self._model.model
        layers = list(backbone.layers)
        for o, idx in enumerate(self._qsa_layer_ids):
            attn = layers[idx].self_attn
            attn.bind_pool(
                qsa_pool_view,
                compressed_owner=(
                    f"comp_{self._layout.comp_region(o)}",
                    self._layout.comp_slot(o),
                ),
                main_owner=(
                    f"pair_{self._layout.main_region(o)}",
                    self._layout.main_slot(o),
                ),
                ring_pool=state_pool_view,
            )
        for idx in self._gdn_layer_ids:
            layers[idx].linear_attn.cache_owners = (state_pool_view,)
        for idx in self._ple_layer_ids:
            layers[idx].ple.cache_owners = (state_pool_view,)

    def _forward_layers(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        mamba_state_indices: Any,
        mamba_ckpt_indices: Any = None,
        mamba_slot_read_offsets: Any = None,
    ) -> tuple[Any, ...]:
        from vllm.forward_context import set_forward_context

        qsa_pool, state_pool = kv_caches[0], kv_caches[1]
        ngram_context = qwen4_exp_pool.read_ngram_context(
            state_pool,
            self._layout,
            mamba_state_indices,
            kv_lens,
            mamba_ckpt_indices,
            mamba_slot_read_offsets,
        )
        valid_tokens = _valid_tokens(query_start_loc, req_dist)
        qsa_view = self._layout.kernel_view(qsa_pool)
        state_view = self._layout.kernel_view(state_pool)
        self._bind_pools_for_layers(qsa_view, state_view)
        attn_md = self._build_attn_metadata(
            block_tables=block_tables,
            kv_lens=kv_lens,
            query_start_loc=query_start_loc,
            req_dist=req_dist,
            mamba_state_indices=mamba_state_indices,
            mamba_ckpt_indices=mamba_ckpt_indices,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
        )
        with (
            universal_adapter._weights_bound_in_place(
                self._model, self._expand_aliases(weights)
            ),
            set_forward_context(attn_md, self._vllm_config),
        ):
            out = self._model(
                input_ids,
                positions,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=mamba_state_indices,
                context_lens=kv_lens,
                valid_tokens=valid_tokens,
                main_block_table=block_tables,
                compressed_block_table=block_tables,
            )
        state_pool = qwen4_exp_pool.write_ngram_context(
            state_view.reshape(state_pool.shape),
            self._layout,
            input_ids,
            query_start_loc,
            ngram_context,
            mamba_state_indices,
            mamba_ckpt_indices,
        )
        qsa_pool = qsa_view.reshape(qsa_pool.shape)
        if self._has_mtp and isinstance(out, tuple):
            mixed, raw_hidden = out[0], out[1]
            return ([qsa_pool, state_pool], mixed, raw_hidden)
        return ([qsa_pool, state_pool], out)

    def _forward_megakernel(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        mamba_state_indices: Any,
        mamba_ckpt_indices: Any = None,
        mamba_slot_read_offsets: Any = None,
    ) -> tuple[Any, ...]:
        from vllm.forward_context import set_forward_context

        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_gdn_state import (
            Qwen38GdnPoolLayout,
        )

        assert self._whole is not None and self._segments is not None
        qsa_pool, state_pool = kv_caches[0], kv_caches[1]
        ngram_context = qwen4_exp_pool.read_ngram_context(
            state_pool,
            self._layout,
            mamba_state_indices,
            kv_lens,
            mamba_ckpt_indices,
            mamba_slot_read_offsets,
        )
        valid_tokens = _valid_tokens(query_start_loc, req_dist)
        qsa_view = self._layout.kernel_view(qsa_pool)
        state_view = self._layout.kernel_view(state_pool)
        self._bind_pools_for_layers(qsa_view, state_view)
        gdn_layout = Qwen38GdnPoolLayout.from_pool(state_view)
        self._segments.bind_pool(state_view, gdn_layout)
        self._whole.bind_pool(qsa_view, gdn_layout, state_pool=state_view)
        attn_md = self._build_attn_metadata(
            block_tables=block_tables,
            kv_lens=kv_lens,
            query_start_loc=query_start_loc,
            req_dist=req_dist,
            mamba_state_indices=mamba_state_indices,
            mamba_ckpt_indices=mamba_ckpt_indices,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
        )
        backbone = self._model.model
        with (
            universal_adapter._weights_bound_in_place(
                self._model, self._expand_aliases(weights)
            ),
            set_forward_context(attn_md, self._vllm_config),
        ):
            out = type(backbone).forward_wholestep(
                backbone,
                input_ids,
                positions,
                self._segments,
                self._whole,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=mamba_state_indices,
                context_lens=kv_lens,
                valid_tokens=valid_tokens,
                main_block_table=block_tables,
                compressed_block_table=block_tables,
            )
        state_pool = qwen4_exp_pool.write_ngram_context(
            state_view.reshape(state_pool.shape),
            self._layout,
            input_ids,
            query_start_loc,
            ngram_context,
            mamba_state_indices,
            mamba_ckpt_indices,
        )
        qsa_pool = qsa_view.reshape(qsa_pool.shape)
        if self._has_mtp and isinstance(out, tuple):
            mixed, raw_hidden = out[0], out[1]
            return ([qsa_pool, state_pool], mixed, raw_hidden)
        return ([qsa_pool, state_pool], out)

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return self._forward_layers(*args, **kwargs)

    # ------------------------------------------------------------------ logits & sampling
    def compute_logits(self, hidden_states: Any, lm_head_weight: Any) -> Any:
        lm_head = self._model.lm_head
        with universal_adapter._weights_bound_in_place(
            lm_head, {"weight": lm_head_weight}
        ):
            return self._model.compute_logits(hidden_states)

    def sample_tokens(
        self,
        logits: Any,
        *,
        temperature: Any | None = None,
        top_k: Any | None = None,
        top_p: Any | None = None,
        min_p: Any | None = None,
        uniform: Any | None = None,
        repetition_penalty: Any | None = None,
        presence_penalty: Any | None = None,
        frequency_penalty: Any | None = None,
        history: Any | None = None,
        output_start: Any | None = None,
    ) -> Any:
        if temperature is None:
            return sampling.greedy_tokens(logits)
        if repetition_penalty is not None:
            return sampling.penalized_sample_tokens(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                uniform=uniform,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                history=history,
                output_start=output_start,
            )
        if top_k is not None:
            return sampling.stochastic_sample_tokens(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                uniform=uniform,
            )
        return sampling.temperature_sample_tokens(
            logits,
            temperature=temperature,
            uniform=uniform,
        )

    # ------------------------------------------------------------------ MTP draft
    def mtp_draft(
        self,
        weights: Mapping[str, Any],
        kv_caches: Sequence[Any],
        *,
        input_ids: Any,
        positions: Any,
        kv_lens: Any,
        block_tables: Any,
        query_start_loc: Any,
        req_dist: Any,
        last_token_indices: Any,
        aux_hidden_states: Any,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Runs Qwen4Exp's MTP drafter over ``mtp_pool`` for ``k`` steps."""
        from vllm.forward_context import set_forward_context

        from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.qwen38_draft import (
            LOOP_T,
            STEP0_T,
        )
        from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.shard_argmax import (
            greedy_draft_token,
        )

        cfg = self._export_config
        k = int(cfg.speculative_config["num_speculative_tokens"])  # type: ignore[index]
        mtp = self._mtp_draft
        assert mtp is not None
        mtp_pool = kv_caches[0]
        mtp_view = self._layout.kernel_view(mtp_pool)
        pages_per_seq = max(
            1, (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size
        )
        bt_2d = block_tables.reshape(cfg.max_num_seqs, pages_per_seq)
        ring, main, comp = self._layout.mtp_tables(bt_2d)

        mtp_attn = mtp.model.layers[0].self_attn
        mtp_attn.bind_pool(
            mtp_view,
            compressed_owner=(mtp_attn.prefix + ".compressed_k", 0),
            main_owner=(mtp_attn.prefix, -1),
        )
        qsl = query_start_loc.to(torch.int32)
        q_lens = qsl[1:] - qsl[:-1]
        step0_seq_lens = kv_lens.to(torch.int32) + q_lens
        attn_md = {
            mtp_attn.prefix: AttentionMetadata(
                query_start_loc=qsl,
                seq_lens=step0_seq_lens,
                block_tables=main.reshape(-1),
            ),
            mtp_attn.prefix + ".raw_ring": AttentionMetadata(
                block_tables=ring.reshape(-1),
            ),
            mtp_attn.compressed_cache_name: AttentionMetadata(
                block_tables=comp.reshape(-1),
            ),
        }

        mtp_weights = {
            name.removeprefix("mtp."): val
            for name, val in weights.items()
            if name.startswith("mtp.")
        }
        target_weights = {
            name: val for name, val in weights.items() if not name.startswith("mtp.")
        }
        bucket_size = int(input_ids.shape[0])
        use_mk_draft = (
            self._mk_draft is not None
            and bucket_size <= _WHOLESTEP_MAX_ROWS
            and bucket_size % STEP0_T == 0
        )
        if use_mk_draft:
            object.__setattr__(self._mk_draft, "pool", mtp_view)

        tokens: list[torch.Tensor] = []
        idx = last_token_indices.to(torch.int64).clamp(0, bucket_size - 1)
        loop_starts = torch.arange(
            cfg.max_num_seqs + 1, dtype=torch.int32, device=positions.device
        )
        with (
            universal_adapter._weights_bound_in_place(
                self._model, self._expand_aliases(target_weights)
            ),
            universal_adapter._weights_bound_in_place(mtp, mtp_weights),
            set_forward_context(attn_md, self._vllm_config),
        ):
            if use_mk_draft:
                carry0, tok0 = mtp.mk_draft_step(
                    input_ids,
                    positions,
                    aux_hidden_states,
                    STEP0_T,
                    starts=qsl,
                    seq_lens=step0_seq_lens,
                )
                tok = tok0[idx].to(torch.int32)
                tokens.append(tok)
                cur_h = carry0[idx]
                cur_pos = positions[idx]
                cur_seq = step0_seq_lens
                for _ in range(1, k):
                    cur_pos = cur_pos + 1
                    cur_seq = cur_seq + 1
                    cur_h, tok = mtp.mk_draft_step(
                        tok,
                        cur_pos,
                        cur_h,
                        LOOP_T,
                        starts=loop_starts,
                        seq_lens=cur_seq,
                    )
                    tok = tok.to(torch.int32)
                    tokens.append(tok)
            else:
                out0 = mtp(input_ids, positions, aux_hidden_states)
                last_h, carry_h = out0 if isinstance(out0, tuple) else (out0, out0)
                tok = greedy_draft_token(mtp, last_h[idx]).to(torch.int32)
                tokens.append(tok)
                cur_h = carry_h[idx]
                cur_pos = positions[idx]
                cur_seq = step0_seq_lens
                for step_i in range(1, k):
                    cur_pos = cur_pos + 1
                    cur_seq = cur_seq + 1
                    attn_md[mtp_attn.prefix] = AttentionMetadata(
                        query_start_loc=loop_starts,
                        seq_lens=cur_seq,
                        block_tables=main.reshape(-1),
                    )
                    out_i = mtp(tok, cur_pos, cur_h, spec_step_idx=step_i)
                    lh, cur_h = out_i if isinstance(out_i, tuple) else (out_i, out_i)
                    tok = greedy_draft_token(mtp, lh).to(torch.int32)
                    tokens.append(tok)

        draft_tokens = torch.stack(tokens, dim=1)
        return [mtp_view.reshape(mtp_pool.shape)], draft_tokens
