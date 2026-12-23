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
"""Model geometry, canonical model identity registry, and support guards."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Literal, get_args

from .constants import (
    BF16_BYTES,
    BLOCK_PARALLEL_ENABLED,
    CSA2_INDEX_RECORD_BYTES,
    DRAFT_PROJECTION_HIDDEN_VECTORS,
    FP8_BYTES,
    FP8_UE8M0_BYTES,
    FP32_BYTES,
    GLU_MATMUL_COUNT,
    HF_REPO_TO_CANONICAL_ID,
    HYBRID_PATTERN_MAP,
    KV_DTYPE_BYTES,
    LAYER_TYPE_MAP,
    LINEAR_ATTENTION_LAYER_TOKENS,
    MULTIMODAL_KEYS,
    NON_GATED_MATMUL_COUNT,
    QSA_RAW_RING_TILE_ROWS,
    SUPPORTED_MODELS,
    VALID_LAYER_TOKENS,
    WEIGHT_BLOCK_DIM_LEN,
    ModelSpec,
)

__all__ = [
    "DraftSpec",
    "ExecutionMode",
    "HOST_TABLE_RESIDENCY_MODES",
    "HostTableResidency",
    "HostTableSpec",
    "KeyTracker",
    "LayerCounts",
    "ModelGeometry",
    "ModelIdentity",
    "SparseAttnSpec",
    "UnsupportedArchitectureError",
    "balanced_pp_stage_ranges",
    "count_layer_types",
    "draft_layer_geometry",
    "from_hf_config",
    "host_table_hbm_fraction",
    "host_table_resident_scale",
    "resolve_draft_kv_dtype",
    "resolve_model_identity",
    "slice_geometry_layers",
    "supports",
]

type ExecutionMode = Literal["full", "ced"]
type HostTableResidency = Literal["auto", "hbm", "host", "first"]
HOST_TABLE_RESIDENCY_MODES: tuple[HostTableResidency, ...] = get_args(
    HostTableResidency.__value__
)


class KeyTracker(Mapping[str, object]):
    """Read-only mapping wrapper that records dotted paths on value reads."""

    def __init__(
        self,
        data: Mapping[str, object],
        *,
        prefix: str = "",
        consumed: set[str] | None = None,
    ) -> None:
        """Initialize tracker over ``data`` sharing a consumed-path set."""
        self._data = data
        self._prefix = prefix
        self._consumed: set[str] = consumed if consumed is not None else set()
        self._children: dict[str, KeyTracker] = {}

    @property
    def raw_data(self) -> Mapping[str, object]:
        """Return the underlying mapping without recording key reads."""
        return self._data

    @property
    def consumed_keys(self) -> frozenset[str]:
        """Return dotted key paths whose values were accessed."""
        return frozenset(self._consumed)

    def _path(self, key: str) -> str:
        """Return dotted key path relative to this mapping prefix."""
        return f"{self._prefix}.{key}" if self._prefix else key

    def __contains__(self, key: object) -> bool:
        """Check key presence without marking it as consumed."""
        return key in self._data

    def __getitem__(self, key: str) -> object:
        """Return value for ``key`` and record its dotted path as consumed."""
        val = self._data[key]
        path = self._path(key)
        self._consumed.add(path)
        if isinstance(val, Mapping) and not isinstance(val, KeyTracker):
            child = self._children.get(key)
            if child is None:
                child = KeyTracker(val, prefix=path, consumed=self._consumed)
                self._children[key] = child
            return child
        return val

    def __iter__(self) -> Iterator[str]:
        """Iterate keys without marking them as consumed."""
        return iter(self._data)

    def __len__(self) -> int:
        """Return key count of the underlying mapping."""
        return len(self._data)

    def __str__(self) -> str:
        """Format underlying mapping string without marking keys consumed."""
        return repr(self._data)

    def __repr__(self) -> str:
        """Format underlying mapping representation without marking keys consumed."""
        return repr(self._data)


def _first_present(mapping: Mapping[str, object], *keys: str) -> object:
    """Return first truthy value across ``keys``, failing on conflicting aliases."""
    chosen: object = None
    chosen_key: str | None = None
    for key in keys:
        if key not in mapping:
            continue
        val = mapping[key]
        if val is None or val == 0:
            continue
        if chosen is None:
            chosen = val
            chosen_key = key
        elif val != chosen:
            msg = (
                f"Conflicting HF config alias keys: {chosen_key}={chosen!r} "
                f"vs {key}={val!r}"
            )
            raise ValueError(msg)
    return chosen


def _first_non_none(
    mappings: Sequence[Mapping[str, object]],
    *keys: str,
) -> object:
    """Return first non-None value across scopes and keys without short-circuiting."""
    chosen: object = None
    for mapping in mappings:
        for key in keys:
            if key in mapping:
                val = mapping[key]
                if chosen is None and val is not None:
                    chosen = val
    return chosen


def _as_mapping(value: object) -> Mapping[str, object]:
    """Return value as a mapping when compatible with HF config JSON, else empty."""
    return value if isinstance(value, Mapping) else {}


def _as_sequence(value: object) -> Sequence[object] | None:
    """Return value as a non-string sequence when valid, else None."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return None


def _as_int(value: object, default: int = 0) -> int:
    """Convert JSON scalar number or numeric string to int cleanly."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        return int(value)
    return default


def _as_float(value: object, default: float = 0.0) -> float:
    """Convert JSON scalar number or numeric string to float cleanly."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float, str)):
        return float(value)
    return default


class UnsupportedArchitectureError(ValueError):
    """Raised when a HuggingFace config describes an unmodeled architecture."""


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """Canonical resolved model identity from HF config and optional repo ID."""

    canonical_id: str
    model_type: str
    architectures: tuple[str, ...]
    hf_repo: str | None = None


_MODEL_TYPE_TO_SPEC: dict[str, ModelSpec] = {
    mt: spec for spec in SUPPORTED_MODELS.values() for mt in spec.model_types
}
_VALID_INDEXER_TYPES: frozenset[str] = frozenset({"full", "shared"})
_MLP_LAYER_TYPE_MAP: dict[str, str] = {"dense": "dense", "sparse": "moe", "moe": "moe"}


@dataclass(frozen=True, slots=True)
class LayerCounts:
    """Transformer layer counts grouped by attention and recurrence family.

    `mla` and `eff_mla` include DSA layers (`mla >= dsa`), so `attn_total`
    (`gqa + swa + mla`) spans all KV-bearing attention layers without double
    counting.
    """

    gqa: int = 0
    swa: int = 0
    mla: int = 0
    dsa: int = 0
    gdn: int = 0
    kda: int = 0
    eff_gqa: float = 0.0
    eff_swa: float = 0.0
    eff_mla: float = 0.0
    eff_dsa: float = 0.0

    @property
    def attn_total(self) -> int:
        """Total number of KV-bearing attention layers."""
        return self.gqa + self.swa + self.mla


def _require_non_negative(label: str, *values: float) -> None:
    """Validate that every physical dimension or byte width is finite and >= 0."""
    if any((not math.isfinite(val)) or val < 0.0 for val in values):
        msg = f"{label} numeric fields must be finite and >= 0"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class SparseAttnSpec:
    """Pure-physics specification for sparse attention (CSA2, MSA, or QSA)."""

    kind: Literal["csa2", "msa", "qsa"]
    kv_source_layer_ids: tuple[int, ...] = ()
    index_source_layer_ids: tuple[int, ...] = ()
    candidate_scan_cap: int = 0
    index_record_bytes: float = 0.0
    compressed_key_bytes_per_tok: float = 0.0
    index_cache_sharded: bool = False
    sparse_block_size: int = 0
    sparse_topk_blocks: int = 0
    sparse_local_block: int = 0
    dcp_span: str = "kv_head_group"
    ced_boundary: int = 0
    swa_bytes_per_tok: float = 0.0
    o_lora_rank: int = 0
    o_groups: int = 1
    fixed_state_page_bytes: float = 0.0
    ced_post_only: bool = False
    ced_handoff_at_end: bool = False
    swa_only_csa2: bool = False
    indexer_kv_heads: int = 1

    def __post_init__(self) -> None:
        """Validate non-negative sparse attention dimensions and group count."""
        if self.kind not in ("csa2", "msa", "qsa"):
            msg = (
                "SparseAttnSpec.kind must be 'csa2', 'msa', or 'qsa', "
                f"got {self.kind!r}"
            )
            raise ValueError(msg)
        if self.dcp_span not in ("kv_head_group", "tp"):
            msg = (
                "SparseAttnSpec.dcp_span must be 'kv_head_group' or 'tp', "
                f"got {self.dcp_span!r}"
            )
            raise ValueError(msg)
        if any(lid < 0 for lid in self.kv_source_layer_ids):
            msg = (
                "SparseAttnSpec.kv_source_layer_ids must be >= 0, "
                f"got {self.kv_source_layer_ids}"
            )
            raise ValueError(msg)
        if any(lid < 0 for lid in self.index_source_layer_ids):
            msg = (
                "SparseAttnSpec.index_source_layer_ids must be >= 0, "
                f"got {self.index_source_layer_ids}"
            )
            raise ValueError(msg)
        if self.o_groups < 1:
            msg = f"SparseAttnSpec.o_groups must be >= 1, got {self.o_groups}"
            raise ValueError(msg)
        if self.indexer_kv_heads < 1:
            msg = (
                "SparseAttnSpec.indexer_kv_heads must be >= 1, "
                f"got {self.indexer_kv_heads}"
            )
            raise ValueError(msg)
        _require_non_negative(
            "SparseAttnSpec",
            self.candidate_scan_cap,
            self.index_record_bytes,
            self.compressed_key_bytes_per_tok,
            self.sparse_block_size,
            self.sparse_topk_blocks,
            self.sparse_local_block,
            self.ced_boundary,
            self.swa_bytes_per_tok,
            self.o_lora_rank,
            self.fixed_state_page_bytes,
        )


@dataclass(frozen=True, slots=True)
class HostTableSpec:
    """Pure-physics specification for a large host- or HBM-resident lookup table."""

    name: str
    layer_ids: tuple[int, ...]
    elem_count: int
    scale_ratio: float = 0.0
    fixed_elem_bytes: float = 0.0
    table_dtype_role: Literal["w_expert", "w_dense", "w_aux"] = "w_expert"
    dense_proj_dtype_role: Literal["w_dense", "w_aux"] = "w_dense"
    default_hbm_resident: bool = False
    shard_axis: Literal["tp", "dp_local"] = "tp"
    h2d_bytes_per_tok: float = 0.0
    h2d_elems_per_tok: float = 0.0
    state_bytes_per_req: float = 0.0
    dense_proj_params: int = 0
    resident_on_first: bool | None = None

    def __post_init__(self) -> None:
        """Validate non-negative sizes and 0-indexed layer IDs."""
        if any(layer_id < 0 for layer_id in self.layer_ids):
            msg = f"HostTableSpec.layer_ids must be 0-indexed, got {self.layer_ids}"
            raise ValueError(msg)
        _require_non_negative(
            "HostTableSpec",
            self.elem_count,
            self.scale_ratio,
            self.fixed_elem_bytes,
            self.h2d_bytes_per_tok,
            self.h2d_elems_per_tok,
            self.state_bytes_per_req,
            self.dense_proj_params,
        )


@dataclass(frozen=True, slots=True)
class DraftSpec:
    """Pure-physics specification for an MTP or parallel block drafter."""

    kind: Literal["mtp", "dspark"]
    num_layers: int
    layer_kind: str
    num_experts: int = 0
    top_k: int = 0
    moe_inter: int = 0
    shared_inter: int | None = None
    dense_inter: int = 0
    sliding_window: int | None = None
    block_size: int = 1
    fc_in_mult: int = 1
    fc_replicated: bool = False
    markov_rank: int = 0
    draft_kv_dtype: str = ""
    skip_draft_kv_on_offload: bool = False
    single_row_lm_head_verify: bool = False
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    attn_output_gate: bool | None = None

    def __post_init__(self) -> None:
        """Validate non-negative draft layer counts and block size."""
        if self.num_layers < 1:
            msg = f"DraftSpec.num_layers must be >= 1, got {self.num_layers}"
            raise ValueError(msg)
        if self.block_size < 1:
            msg = f"DraftSpec.block_size must be >= 1, got {self.block_size}"
            raise ValueError(msg)
        _require_non_negative(
            "DraftSpec",
            self.num_layers,
            self.num_experts,
            self.top_k,
            self.moe_inter,
            0 if self.shared_inter is None else self.shared_inter,
            self.dense_inter,
            0 if self.sliding_window is None else self.sliding_window,
            self.fc_in_mult,
            self.markov_rank,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )


def host_table_hbm_fraction(
    spec: HostTableSpec,
    spec_index: int,
    residency: HostTableResidency,
    *,
    num_layers: int = 1,
) -> float:
    """Return fraction of ``spec`` resident in HBM under ``residency``."""
    if residency in ("hbm", "host"):
        return 1.0 if residency == "hbm" else 0.0
    if residency == "auto":
        return 1.0 if spec.default_hbm_resident else 0.0
    if spec.resident_on_first is not None:
        return 1.0 if spec.resident_on_first else 0.0
    if spec_index > 0:
        return 0.0
    layer_span = len(spec.layer_ids) if spec.layer_ids else num_layers
    return 1.0 / float(max(1, layer_span))


def host_table_resident_scale(
    spec: HostTableSpec,
    spec_index: int,
    residency: HostTableResidency,
    stage_scale: float,
) -> float:
    """Return PP stage scale for HBM-resident table storage and lookups."""
    is_first_resident = (
        residency == "first" and spec.resident_on_first is None and spec_index == 0
    )
    return 1.0 if is_first_resident else stage_scale


def balanced_pp_stage_ranges(
    num_layers: int,
    pp: int,
) -> tuple[tuple[int, int], ...]:
    """Return front-loaded balanced contiguous ``[start, end)`` layer ranges.

    Remainder layers (``num_layers % pp``) are assigned to the earliest stages
    first; the solver separately uses ``balanced_pp_partition`` DP for
    ``VLLM_PP_LAYER_PARTITION`` HBM balancing.
    """
    if num_layers <= 0:
        return ()
    eff_pp = max(1, min(pp, num_layers))
    base, rem = divmod(num_layers, eff_pp)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for stage_idx in range(eff_pp):
        end = pos + base + (1 if stage_idx < rem else 0)
        ranges.append((pos, end))
        pos = end
    return tuple(ranges)


@dataclass(frozen=True, slots=True)
class ModelGeometry:
    """Architecture dimensions shared across attention, recurrence, and FFN families."""

    hidden: int
    num_layers: int
    layer_types: tuple[str, ...]
    num_heads: int
    num_kv_heads: int
    head_dim: int
    attn_output_gate: bool
    linear_k_heads: int
    linear_v_heads: int
    linear_k_dim: int
    linear_v_dim: int
    conv_kernel: int
    num_experts: int
    top_k: int
    moe_inter: int
    shared_inter: int
    vocab: int
    mtp_layers: int
    dense_inter: int = 0
    hc_mult: int = 1
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    index_n_heads: int = 0
    index_head_dim: int = 0
    index_topk: int = 0
    sliding_window: int = 0
    first_k_dense_replace: int = 0
    ple_dim: int = 0
    compress_ratios: tuple[float, ...] = ()
    block_parallel: int = 1
    mtp_inter: int = 0
    n_moe_layers: int | None = None
    n_dense_layers: int | None = None
    weight_block_size: tuple[int, int] = (1, 1)
    global_head_dim: int = 0
    ffn_kinds: tuple[str, ...] = ()
    routed_expert_hidden: int = 0
    ffn_num_matrices: int = GLU_MATMUL_COUNT
    tie_word_embeddings: bool = False
    model_id: str = ""
    indexer_types: tuple[str, ...] = ()
    index_share_for_mtp_iteration: bool = False
    qsa_budget: int = 0
    hc_lowrank: int = 0
    ple_layer_ids: tuple[int, ...] = ()
    max_position_embeddings: int = 0
    sparse_attn: SparseAttnSpec | None = None
    host_tables: tuple[HostTableSpec, ...] = ()
    draft: DraftSpec | None = None
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate host tables and precompute frozen ModelGeometry hash."""
        for spec in self.host_tables:
            if len(set(spec.layer_ids)) != len(spec.layer_ids):
                msg = (
                    f"Duplicate layer_ids in HostTableSpec {spec.name!r}: "
                    f"{spec.layer_ids}"
                )
                raise ValueError(msg)
            if self.num_layers > 0:
                for lid in spec.layer_ids:
                    if lid >= self.num_layers:
                        msg = (
                            f"HostTableSpec {spec.name!r} layer_id {lid} out of range "
                            f"[0, {self.num_layers})"
                        )
                        raise ValueError(msg)
        object.__setattr__(
            self,
            "_hash",
            hash(
                (
                    self.hidden,
                    self.num_layers,
                    self.layer_types,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.attn_output_gate,
                    self.linear_k_heads,
                    self.linear_v_heads,
                    self.linear_k_dim,
                    self.linear_v_dim,
                    self.conv_kernel,
                    self.num_experts,
                    self.top_k,
                    self.moe_inter,
                    self.shared_inter,
                    self.vocab,
                    self.mtp_layers,
                    self.dense_inter,
                    self.hc_mult,
                    self.q_lora_rank,
                    self.kv_lora_rank,
                    self.qk_nope_head_dim,
                    self.qk_rope_head_dim,
                    self.v_head_dim,
                    self.index_n_heads,
                    self.index_head_dim,
                    self.index_topk,
                    self.sliding_window,
                    self.first_k_dense_replace,
                    self.ple_dim,
                    self.compress_ratios,
                    self.block_parallel,
                    self.mtp_inter,
                    self.n_moe_layers,
                    self.n_dense_layers,
                    self.weight_block_size,
                    self.global_head_dim,
                    self.ffn_kinds,
                    self.routed_expert_hidden,
                    self.ffn_num_matrices,
                    self.tie_word_embeddings,
                    self.model_id,
                    self.indexer_types,
                    self.index_share_for_mtp_iteration,
                    self.qsa_budget,
                    self.hc_lowrank,
                    self.ple_layer_ids,
                    self.max_position_embeddings,
                    self.sparse_attn,
                    self.host_tables,
                    self.draft,
                )
            ),
        )

    def __hash__(self) -> int:
        """Return precomputed frozen ModelGeometry hash."""
        return self._hash

    def ffn_layer_counts(self) -> tuple[int, int]:
        """Return (n_moe_ffn, n_dense_ffn) counted from layer_ffn_kinds."""
        kinds = layer_ffn_kinds(self)
        return (kinds.count("moe"), kinds.count("dense"))


def draft_layer_geometry(
    geometry: ModelGeometry, *, single_layer: bool = False
) -> ModelGeometry:
    """Build standalone ModelGeometry describing ``geometry.draft`` layers."""
    draft = geometry.draft
    if draft is None or draft.num_layers <= 0:
        msg = "draft_layer_geometry requires geometry.draft with num_layers > 0"
        raise ValueError(msg)
    num_draft_layers, use_moe, sparse = (
        1 if single_layer else draft.num_layers,
        draft.num_experts > 0,
        geometry.sparse_attn,
    )
    draft_sparse = None
    if sparse is not None and (draft.layer_kind, sparse.kind) in (
        ("csa2", "csa2"),
        ("indexed_attention", "qsa"),
    ):
        is_csa2_draft = sparse.kind == "csa2"
        source_ids = tuple(range(num_draft_layers)) if sparse.kind == "qsa" else ()
        draft_sparse = replace(
            sparse,
            kv_source_layer_ids=source_ids,
            index_source_layer_ids=source_ids,
            ced_boundary=0,
            ced_post_only=False,
            ced_handoff_at_end=False,
            swa_only_csa2=is_csa2_draft,
            candidate_scan_cap=0 if is_csa2_draft else sparse.candidate_scan_cap,
            index_record_bytes=0.0 if is_csa2_draft else sparse.index_record_bytes,
        )
    canonical_kind = LAYER_TYPE_MAP.get(draft.layer_kind, draft.layer_kind)
    keep_mla_dims = canonical_kind in ("mla", "dsa", "csa2")
    is_swa_only_csa2 = draft_sparse is not None and draft_sparse.swa_only_csa2
    keep_indexer_dims = (
        draft.layer_kind in ("dsa", "csa2", "sparse_gqa", "indexed_attention")
        or canonical_kind in ("dsa", "csa2")
    ) and not is_swa_only_csa2
    indexer_types = (
        ("shared",) * num_draft_layers
        if (canonical_kind == "dsa" and geometry.index_share_for_mtp_iteration)
        else ()
    )
    return replace(
        geometry,
        num_layers=num_draft_layers,
        layer_types=(draft.layer_kind,) * num_draft_layers,
        num_heads=draft.num_heads or geometry.num_heads,
        num_kv_heads=draft.num_kv_heads or geometry.num_kv_heads,
        head_dim=draft.head_dim or geometry.head_dim,
        global_head_dim=0,
        routed_expert_hidden=0,
        attn_output_gate=(
            geometry.attn_output_gate
            if draft.attn_output_gate is None
            else draft.attn_output_gate
        ),
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        kv_lora_rank=geometry.kv_lora_rank if keep_mla_dims else 0,
        q_lora_rank=geometry.q_lora_rank if keep_mla_dims else 0,
        qk_nope_head_dim=geometry.qk_nope_head_dim if keep_mla_dims else 0,
        qk_rope_head_dim=geometry.qk_rope_head_dim if keep_mla_dims else 0,
        v_head_dim=geometry.v_head_dim if keep_mla_dims else 0,
        index_n_heads=geometry.index_n_heads if keep_indexer_dims else 0,
        index_head_dim=geometry.index_head_dim if keep_indexer_dims else 0,
        index_topk=geometry.index_topk if keep_indexer_dims else 0,
        num_experts=draft.num_experts if use_moe else 0,
        top_k=(draft.top_k or geometry.top_k) if use_moe else 0,
        moe_inter=(draft.moe_inter or geometry.moe_inter) if use_moe else 0,
        shared_inter=(
            (
                geometry.shared_inter
                if draft.shared_inter is None
                else draft.shared_inter
            )
            if use_moe
            else 0
        ),
        dense_inter=0 if use_moe else (draft.dense_inter or geometry.dense_inter),
        sliding_window=(
            draft.sliding_window
            if draft.sliding_window is not None
            else geometry.sliding_window
        ),
        first_k_dense_replace=0,
        ffn_kinds=("moe" if use_moe else "dense",) * num_draft_layers,
        n_moe_layers=num_draft_layers if use_moe else 0,
        n_dense_layers=0 if use_moe else num_draft_layers,
        compress_ratios=(),
        indexer_types=indexer_types,
        mtp_layers=0,
        ple_dim=0,
        ple_layer_ids=(),
        sparse_attn=draft_sparse,
        host_tables=(),
        draft=None,
    )


def _slice_sparse_spec(
    sparse: SparseAttnSpec | None,
    start: int,
    end: int,
    num_layers: int | None = None,
) -> SparseAttnSpec | None:
    """Rebase SparseAttnSpec source layer IDs and CED boundary into ``[start, end)``."""
    if sparse is None:
        return None
    post_only = sparse.ced_post_only or (0 < sparse.ced_boundary <= start)
    ced_handoff_at_end = not post_only and (
        (start < sparse.ced_boundary == end)
        or (
            start < end == num_layers
            and sparse.ced_boundary == 0
            and sparse.ced_handoff_at_end
        )
    )
    ced_boundary = (
        sparse.ced_boundary - start
        if (not post_only and start < sparse.ced_boundary < end)
        else 0
    )
    return replace(
        sparse,
        kv_source_layer_ids=tuple(
            layer_id - start
            for layer_id in sparse.kv_source_layer_ids
            if start <= layer_id < end
        ),
        index_source_layer_ids=tuple(
            layer_id - start
            for layer_id in sparse.index_source_layer_ids
            if start <= layer_id < end
        ),
        ced_boundary=ced_boundary,
        ced_post_only=post_only,
        ced_handoff_at_end=ced_handoff_at_end,
    )


def _slice_host_tables(
    tables: tuple[HostTableSpec, ...],
    start: int,
    end: int,
    num_layers: int,
) -> tuple[HostTableSpec, ...]:
    """Rebase HostTableSpec entries into ``[start, end)`` preserving residency."""
    out: list[HostTableSpec] = []
    for idx, spec in enumerate(tables):
        rebased = tuple(
            layer_id - start
            for layer_id in sorted(spec.layer_ids)
            if start <= layer_id < end
        )
        if spec.layer_ids and not rebased:
            continue
        layer_fraction = (
            float(len(rebased)) / float(len(spec.layer_ids))
            if spec.layer_ids
            else float(max(0, end - start)) / float(max(1, num_layers))
        )
        resident_on_first = spec.resident_on_first
        if resident_on_first is None:
            if spec.layer_ids:
                first_layer = min(spec.layer_ids)
                if idx > 0 or not (start <= first_layer < end):
                    resident_on_first = False
                elif len(rebased) == 1:
                    resident_on_first = True
            elif idx > 0 or start > 0:
                resident_on_first = False
            elif (end - start) == 1:
                resident_on_first = True
        out.append(
            replace(
                spec,
                layer_ids=rebased,
                elem_count=round(spec.elem_count * layer_fraction),
                h2d_bytes_per_tok=spec.h2d_bytes_per_tok * layer_fraction,
                h2d_elems_per_tok=spec.h2d_elems_per_tok * layer_fraction,
                state_bytes_per_req=spec.state_bytes_per_req * layer_fraction,
                dense_proj_params=round(spec.dense_proj_params * layer_fraction),
                resident_on_first=resident_on_first,
            )
        )
    return tuple(out)


def slice_geometry_layers(
    geometry: ModelGeometry, start: int, end: int
) -> ModelGeometry:
    """Build a contiguous sub-geometry covering layers ``[start, end)``."""
    if not (0 <= start <= end <= geometry.num_layers):
        msg = (
            f"Invalid layer slice [{start}, {end}) for num_layers={geometry.num_layers}"
        )
        raise ValueError(msg)
    layer_count = end - start
    layer_types = geometry.layer_types[start:end] if geometry.layer_types else ()
    compress_ratios = (
        geometry.compress_ratios[start:end]
        if len(geometry.compress_ratios) >= end
        else ()
    )
    ffn_all = layer_ffn_kinds(geometry)
    ffn_slice = ffn_all[start:end] if len(ffn_all) >= end else ("dense",) * layer_count
    n_moe, n_dense = ffn_slice.count("moe"), ffn_slice.count("dense")
    indexer_types = (
        geometry.indexer_types[start:end] if len(geometry.indexer_types) >= end else ()
    )
    rebased_ple = tuple(
        layer_id - start
        for layer_id in geometry.ple_layer_ids
        if start <= layer_id < end
    )
    stage_ple_dim = (
        geometry.ple_dim
        if (not geometry.ple_layer_ids or rebased_ple or "ple" in layer_types)
        else 0
    )
    return replace(
        geometry,
        num_layers=layer_count,
        layer_types=layer_types,
        compress_ratios=compress_ratios,
        indexer_types=indexer_types,
        ffn_kinds=ffn_slice,
        n_moe_layers=n_moe,
        n_dense_layers=n_dense,
        first_k_dense_replace=0 if n_moe > 0 else n_dense,
        mtp_layers=(
            geometry.mtp_layers
            if (layer_count > 0 and end == geometry.num_layers)
            else 0
        ),
        ple_layer_ids=rebased_ple,
        ple_dim=stage_ple_dim,
        sparse_attn=_slice_sparse_spec(
            geometry.sparse_attn, start, end, geometry.num_layers
        ),
        host_tables=_slice_host_tables(
            geometry.host_tables, start, end, geometry.num_layers
        ),
        draft=geometry.draft if end == geometry.num_layers else None,
    )


def _resolve_layer_family(
    layer_tok: str,
    kv_lora_rank: int,
    index_topk: int,
) -> tuple[str, ...]:
    """Map a single layer token to its attention/recurrent model families."""
    if layer_tok == "gqa":
        return ("gqa",)
    mapped = LAYER_TYPE_MAP.get(layer_tok)
    if mapped == "dsa":
        return ("mla", "dsa")
    if mapped is not None:
        return (mapped,)
    if kv_lora_rank > 0 and index_topk > 0:
        return ("mla", "dsa")
    if kv_lora_rank > 0:
        return ("mla",)
    return ("gqa",)


@lru_cache(maxsize=256)
def count_layer_types(geometry: ModelGeometry) -> LayerCounts:
    """Count occurrences of attention/recurrent layers and KV retention weights."""
    counts = {"gqa": 0, "swa": 0, "mla": 0, "dsa": 0, "gdn": 0, "kda": 0}
    kv_sums = {"gqa": 0.0, "swa": 0.0, "mla": 0.0, "dsa": 0.0}
    compress_ratios = geometry.compress_ratios or ()
    num_compress_ratios = len(compress_ratios)
    ignored = {"ffn_only", "mlp", "dense_mlp", "moe", "mtp", "ple"}
    for layer_idx, layer_tok in enumerate(geometry.layer_types):
        if layer_tok in ignored:
            continue
        ratio_i = compress_ratios[layer_idx] if layer_idx < num_compress_ratios else 1.0
        kv_ret = (1.0 / ratio_i) if ratio_i > 1.0 else ratio_i
        for family in _resolve_layer_family(
            layer_tok, geometry.kv_lora_rank, geometry.index_topk
        ):
            counts[family] += 1
            if family in kv_sums:
                kv_sums[family] += kv_ret
    has_compress = bool(compress_ratios)
    return LayerCounts(
        gqa=counts["gqa"],
        swa=counts["swa"],
        mla=counts["mla"],
        dsa=counts["dsa"],
        gdn=counts["gdn"],
        kda=counts["kda"],
        eff_gqa=kv_sums["gqa"] if has_compress else float(counts["gqa"]),
        eff_swa=kv_sums["swa"] if has_compress else float(counts["swa"]),
        eff_mla=kv_sums["mla"] if has_compress else float(counts["mla"]),
        eff_dsa=kv_sums["dsa"] if has_compress else float(counts["dsa"]),
    )


@lru_cache(maxsize=256)
def layer_ffn_kinds(geometry: ModelGeometry) -> tuple[str, ...]:
    """Return per-layer FFN kinds ('dense', 'moe', or 'none') for model geometry."""
    if geometry.ffn_kinds and len(geometry.ffn_kinds) == geometry.num_layers:
        return geometry.ffn_kinds
    if geometry.num_experts > 0:
        first_k = min(geometry.num_layers, geometry.first_k_dense_replace)
        return ("dense",) * first_k + ("moe",) * (geometry.num_layers - first_k)
    return ("dense",) * geometry.num_layers


def _validate_text_config(config: Mapping[str, object]) -> Mapping[str, object]:
    """Validate and extract text_config mapping from top-level config."""
    if not config:
        msg = "Empty HuggingFace config mapping"
        raise UnsupportedArchitectureError(msg)
    has_text_key = "text_config" in config
    subconfig = _as_mapping(config.get("text_config"))
    if has_text_key and not subconfig:
        msg = "Multimodal config has non-mapping text_config"
        raise UnsupportedArchitectureError(msg)
    text_cfg: Mapping[str, object] = subconfig if subconfig else config
    is_multimodal = has_text_key or any(
        multimodal_key in config for multimodal_key in MULTIMODAL_KEYS
    )
    if is_multimodal and not text_cfg.get("hidden_size"):
        msg = "Multimodal config missing extractable text_config.hidden_size"
        raise UnsupportedArchitectureError(msg)
    return text_cfg


def _has_gdn_kda_heads(text_cfg: Mapping[str, object]) -> bool:
    """Return whether text config declares linear or recurrent attention heads."""
    lin_map = _as_mapping(text_cfg.get("linear_attn_config"))
    return bool(
        text_cfg.get("linear_num_key_heads")
        or text_cfg.get("linear_num_value_heads")
        or lin_map.get("num_key_heads")
        or lin_map.get("num_value_heads")
        or lin_map.get("num_heads")
        or text_cfg.get("mamba_num_heads")
        or text_cfg.get("attn_type_list")
        or text_cfg.get("hybrid_override_pattern")
    )


def _allows_csa2(spec: ModelSpec | None) -> bool:
    """Return True when a canonical model spec allows CSA2 sparse attention."""
    return spec is not None and "csa2" in spec.allowed_primitives


_QSA_LAYER_TOKENS: tuple[str, ...] = (
    "full_attention",
    "indexed_attention",
    "gqa",
    "attention",
    "qwen_sparse_attention",
)
_MSA_GQA_LAYER_TOKENS: frozenset[str] = frozenset(
    {"full_attention", "attention", "gqa"}
)


_QSA_TRIGGER_KEYS: tuple[str, ...] = (
    "indexer_budget",
    "indexer_compress_ratio",
    "indexer_kv_heads",
)


def _parse_strict_bool(raw: object, key_name: str) -> bool:
    """Require a JSON boolean value for a config flag."""
    if not isinstance(raw, bool):
        msg = f"{key_name} must be a boolean, got {raw!r}"
        raise TypeError(msg)
    return raw


def _require_optional_mapping(
    raw: object,
    key_name: str,
) -> Mapping[str, object]:
    """Return a mapping when present, or empty when None; reject non-mappings."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        msg = f"{key_name} must be a mapping, got {raw!r}"
        raise TypeError(msg)
    return raw


def _dedup_mappings(
    *mappings: Mapping[str, object] | None,
) -> tuple[Mapping[str, object], ...]:
    """Return non-None mappings deduplicated by object identity in order."""
    seen_ids: set[int] = set()
    unique: list[Mapping[str, object]] = []
    for mapping in mappings:
        if mapping is None or id(mapping) in seen_ids:
            continue
        seen_ids.add(id(mapping))
        unique.append(mapping)
    return tuple(unique)


def _iter_scope_values(
    scopes: tuple[Mapping[str, object], ...],
    keys: tuple[str, ...],
) -> Iterator[tuple[str, object]]:
    """Yield (key, non-None value) across scopes while recording KeyTracker reads."""
    for scope in scopes:
        for key in keys:
            if key not in scope:
                continue
            raw_val = scope[key]
            if raw_val is not None:
                yield key, raw_val


def _validate_false_bool_flags(
    scopes: tuple[Mapping[str, object], ...],
    keys: tuple[str, ...],
    *,
    context: str = "",
) -> None:
    """Reject present strict-bool flags that evaluate to True."""
    prefix = f"{context} " if context else ""
    for key, raw_val in _iter_scope_values(scopes, keys):
        if _parse_strict_bool(raw_val, key):
            msg = f"Unsupported {prefix}{key}=True; fails closed"
            raise UnsupportedArchitectureError(msg)


def _has_active_msa_and_qsa(
    scopes: tuple[Mapping[str, object], ...],
    text_config: Mapping[str, object],
    layer_toks: set[str],
) -> tuple[bool, bool]:
    """Return (has_msa, has_qsa) ignoring explicitly disabled sparse declarations."""
    raw_msa = _require_optional_mapping(
        text_config.get("sparse_attention_config"), "sparse_attention_config"
    )
    raw_use_sparse = raw_msa.get("use_sparse_attention")
    use_sparse = (
        _parse_strict_bool(raw_use_sparse, "use_sparse_attention")
        if raw_use_sparse is not None
        else False
    )
    has_msa = use_sparse or ("sparse_gqa" in layer_toks)
    raw_budget = _first_non_none(scopes, "indexer_budget")
    has_budget = (
        raw_budget is not None
        and _require_int_field(raw_budget, "indexer_budget", min_value=0) > 0
    )
    has_qsa = (
        has_budget
        or any(
            _first_non_none(scopes, key) is not None
            for key in _QSA_TRIGGER_KEYS
            if key != "indexer_budget"
        )
        or ("indexed_attention" in layer_toks)
    )
    return has_msa, has_qsa


_ENGRAM_TRIGGER_KEYS: tuple[str, ...] = (
    "engram_layer_ids",
    "engram_num_embeddings",
    "engram_head_dim",
    "engram_n_heads",
    "engram_max_ngram_size",
)
_PLE_NGRAM_TRIGGER_KEYS: tuple[str, ...] = (
    "ngram_size",
    "heads_per_ngram",
    "ngram_vocab_size_base",
)
_INLINE_DSPARK_TRIGGER_KEYS: tuple[str, ...] = (
    "dspark_block_size",
    "dspark_n_routed_experts",
    "dspark_num_experts_per_tok",
    "dspark_target_layer_ids",
    "dspark_markov_rank",
    "dspark_use_dense_ffn",
    "dspark_ffn_hidden_size",
)
_MTP_BLOCK_TRIGGER_KEYS: tuple[str, ...] = (
    "layer_types",
    "num_hidden_layers",
    "hybrid",
    "mtp_use_hidden_state_from_layer",
)


def _validate_allowed_primitives(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    spec: ModelSpec | None,
) -> None:
    """Fail closed when config declares disallowed structural primitives."""
    allowed = spec.allowed_primitives if spec is not None else frozenset()
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw_layer_types = _as_sequence(text_config.get("layer_types"))
    layer_toks = (
        {str(item) for item in raw_layer_types}
        if raw_layer_types is not None
        else set()
    )
    fam_name = spec.canonical_id if spec is not None else "unlisted"
    if "csa2" in layer_toks and not _allows_csa2(spec):
        msg = (
            f"CSA2 layer token ('csa2') is not allowed for canonical model {fam_name!r}"
        )
        raise UnsupportedArchitectureError(msg)
    raw_mtp = _first_non_none(scopes, "mtp")
    mtp_layer_toks: set[str] = set()
    if isinstance(raw_mtp, Mapping):
        raw_mtp_lt = _as_sequence(raw_mtp.get("layer_types"))
        if raw_mtp_lt is not None:
            mtp_layer_toks = {str(item) for item in raw_mtp_lt}
    has_msa, has_qsa = _has_active_msa_and_qsa(scopes, text_config, layer_toks)
    has_qsa = has_qsa or ("indexed_attention" in mtp_layer_toks)
    has_engram = any(text_config.get(key) is not None for key in _ENGRAM_TRIGGER_KEYS)
    has_ple_ngram = any(
        _first_non_none(scopes, key) is not None for key in _PLE_NGRAM_TRIGGER_KEYS
    )
    has_inline_dspark = any(
        text_config.get(key) is not None for key in _INLINE_DSPARK_TRIGGER_KEYS
    )
    has_mtp_block = isinstance(raw_mtp, Mapping) and any(
        key in raw_mtp for key in _MTP_BLOCK_TRIGGER_KEYS
    )
    checks: tuple[tuple[str, bool, str], ...] = (
        ("msa", has_msa, "MSA sparse_attention_config"),
        ("qsa", has_qsa, "QSA indexer_budget / indexer_compress_ratio"),
        ("engram", has_engram, "Engram host-table keys"),
        ("ple_ngram", has_ple_ngram, "PLE n-gram host-table keys"),
        ("inline_dspark", has_inline_dspark, "inline DSpark draft keys"),
        ("mtp_block", has_mtp_block, "nested mtp block"),
    )
    for prim_name, present, desc in checks:
        if present and prim_name not in allowed:
            msg = (
                f"{desc} ({prim_name!r}) are not allowed for canonical model "
                f"{fam_name!r}"
            )
            raise UnsupportedArchitectureError(msg)


def _is_csa2_config(text_config: Mapping[str, object]) -> bool:
    """Return True when config declares CSA2 sparse KV or index source layers."""
    return (
        text_config.get("kv_source_layer_ids") is not None
        or text_config.get("index_source_layer_ids") is not None
    )


def _require_int_field(
    raw: object,
    key_name: str,
    *,
    min_value: int = 0,
) -> int:
    """Validate that a present config scalar is an integer >= min_value."""
    if type(raw) is not int:
        msg = f"{key_name} must be an integer >= {min_value}, got {raw!r}"
        raise ValueError(msg)
    if raw < min_value:
        msg = f"{key_name} must be >= {min_value}, got {raw!r}"
        raise ValueError(msg)
    return raw


def _resolve_non_negative_int(mapping: Mapping[str, object], key: str) -> int:
    """Parse an optional integer config field, rejecting invalid or negative values."""
    raw = mapping.get(key)
    if raw is None:
        return 0
    return _require_int_field(raw, key, min_value=0)


def _parse_layer_id_tuple(
    raw: object,
    key_name: str,
    num_layers: int,
) -> tuple[int, ...]:
    """Parse and range-check unique 0-based layer indices."""
    if raw is None:
        return ()
    seq = _as_sequence(raw)
    if seq is None:
        msg = f"{key_name} must be a sequence of layer indices, got {raw!r}"
        raise ValueError(msg)
    ids: list[int] = []
    seen: set[int] = set()
    for item in seq:
        if type(item) is not int:
            msg = f"{key_name} entry {item!r} must be an integer in [0, {num_layers})"
            raise ValueError(msg)
        if item < 0 or (num_layers > 0 and item >= num_layers):
            msg = f"{key_name} entry {item!r} out of 0-based range [0, {num_layers})"
            raise ValueError(msg)
        if item in seen:
            msg = f"Duplicate {key_name} entries: {tuple(seq)!r}"
            raise ValueError(msg)
        seen.add(item)
        ids.append(item)
    return tuple(ids)


def _resolve_csa2_sparse_spec(
    text_config: Mapping[str, object],
    num_layers: int,
    head_dim: int,
    sliding_window: int,
    *,
    index_topk: int = 0,
) -> SparseAttnSpec | None:
    """Build CSA2 SparseAttnSpec when sparse KV/index source layers are declared."""
    raw_kv = text_config.get("kv_source_layer_ids")
    raw_idx = text_config.get("index_source_layer_ids")
    if raw_kv is None and raw_idx is None:
        return None
    kv_sources = _parse_layer_id_tuple(raw_kv, "kv_source_layer_ids", num_layers)
    index_sources = _parse_layer_id_tuple(raw_idx, "index_source_layer_ids", num_layers)
    if not kv_sources and not index_sources:
        msg = (
            "CSA2 config must declare non-empty kv_source_layer_ids or "
            "index_source_layer_ids"
        )
        raise ValueError(msg)
    if index_sources and index_topk <= 0:
        msg = (
            "CSA2 config with index_source_layer_ids requires positive index_topk, "
            f"got {index_topk}"
        )
        raise ValueError(msg)
    raw_cand_blocks = text_config.get("candidate_topk_blocks")
    raw_cand_block_size = text_config.get("candidate_block_size")
    if (raw_cand_blocks is None) != (raw_cand_block_size is None):
        msg = (
            "CSA2 requires both candidate_topk_blocks and candidate_block_size together"
        )
        raise ValueError(msg)
    cand_blocks = (
        _require_int_field(raw_cand_blocks, "candidate_topk_blocks", min_value=1)
        if raw_cand_blocks is not None
        else 0
    )
    cand_block_size = (
        _require_int_field(raw_cand_block_size, "candidate_block_size", min_value=1)
        if raw_cand_block_size is not None
        else 0
    )
    candidate_scan_cap = (
        cand_blocks * cand_block_size
        if (cand_blocks > 0 and cand_block_size > 0)
        else 0
    )
    raw_ced = text_config.get("candidate_source_layer_id")
    ced_boundary = (
        _require_int_field(raw_ced, "candidate_source_layer_id", min_value=1)
        if raw_ced is not None
        else 0
    )
    if raw_ced is not None and ced_boundary >= num_layers:
        msg = f"candidate_source_layer_id {raw_ced!r} out of range [1, {num_layers})"
        raise ValueError(msg)
    raw_o_lora = text_config.get("o_lora_rank")
    o_lora_rank = (
        _require_int_field(raw_o_lora, "o_lora_rank", min_value=0)
        if raw_o_lora is not None
        else 0
    )
    raw_o_groups = text_config.get("o_groups")
    o_groups = (
        _require_int_field(raw_o_groups, "o_groups", min_value=1)
        if raw_o_groups is not None
        else 1
    )
    raw_num_heads = text_config.get("num_attention_heads")
    if o_lora_rank > 0 and raw_num_heads is not None:
        num_heads = _require_int_field(
            raw_num_heads, "num_attention_heads", min_value=1
        )
        if o_groups > num_heads or num_heads % o_groups != 0:
            msg = (
                f"CSA2 o_groups={o_groups} must divide num_attention_heads={num_heads}"
            )
            raise ValueError(msg)
    raw_index_hd = _first_non_none((text_config,), "index_head_dim", "indexer_head_dim")
    index_head_dim = (
        _require_int_field(raw_index_hd, "index_head_dim", min_value=1)
        if raw_index_hd is not None
        else 0
    )
    index_record_bytes = (
        float(index_head_dim) * FP8_BYTES + FP32_BYTES
        if index_head_dim > 0
        else CSA2_INDEX_RECORD_BYTES
    )
    swa_bytes = (
        float(head_dim) * BF16_BYTES
        if (sliding_window > 0 and text_config.get("use_sliding_window") is not False)
        else 0.0
    )
    return SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=kv_sources,
        index_source_layer_ids=index_sources,
        candidate_scan_cap=candidate_scan_cap,
        index_record_bytes=index_record_bytes,
        ced_boundary=ced_boundary,
        swa_bytes_per_tok=swa_bytes,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
    )


def _resolve_qsa_sparse_spec(
    scopes: tuple[Mapping[str, object], ...],
    layer_types: tuple[str, ...],
    dims: tuple[int, int, int, int, int],
) -> SparseAttnSpec | None:
    """Build SparseAttnSpec(kind='qsa') when config declares QSA indexer keys."""
    kv_lora_rank, head_dim, index_head_dim, _num_kv_heads, qsa_budget = dims
    raw_budget = _first_non_none(scopes, "indexer_budget")
    if raw_budget is not None:
        _require_int_field(raw_budget, "indexer_budget", min_value=0)
    raw_ratio = _first_non_none(scopes, "indexer_compress_ratio")
    raw_idx_kv_heads = _first_non_none(scopes, "indexer_kv_heads")
    compress_ratio = (
        _require_int_field(raw_ratio, "indexer_compress_ratio", min_value=1)
        if raw_ratio is not None
        else 0
    )
    indexer_kv_heads = (
        _require_int_field(raw_idx_kv_heads, "indexer_kv_heads", min_value=1)
        if raw_idx_kv_heads is not None
        else 1
    )
    has_other_qsa_keys = raw_ratio is not None or raw_idx_kv_heads is not None
    if kv_lora_rank <= 0 and has_other_qsa_keys and qsa_budget <= 0:
        msg = (
            "QSA indexer_budget must be a positive integer when QSA indexer "
            "keys are configured"
        )
        raise ValueError(msg)
    if kv_lora_rank > 0 or (qsa_budget <= 0 and compress_ratio <= 0):
        return None
    eff_ratio = compress_ratio if compress_ratio > 0 else 1
    if qsa_budget > 0 and (qsa_budget < eff_ratio or qsa_budget % eff_ratio != 0):
        msg = (
            f"QSA indexer_budget={qsa_budget} must be a positive multiple of "
            f"indexer_compress_ratio={eff_ratio}"
        )
        raise ValueError(msg)
    qsa_layer_ids = tuple(
        idx for idx, tok in enumerate(layer_types) if tok in _QSA_LAYER_TOKENS
    )
    if not qsa_layer_ids:
        return None
    raw_ring_rows = (
        (eff_ratio + QSA_RAW_RING_TILE_ROWS - 1) // QSA_RAW_RING_TILE_ROWS
    ) * QSA_RAW_RING_TILE_ROWS
    eff_index_hd = index_head_dim if index_head_dim > 0 else head_dim
    comp_key_bytes = (
        float(indexer_kv_heads * eff_index_hd) * BF16_BYTES / float(eff_ratio)
    )
    fixed_ring_bytes = (
        float(raw_ring_rows * indexer_kv_heads * eff_index_hd) * BF16_BYTES
    )
    return SparseAttnSpec(
        kind="qsa",
        kv_source_layer_ids=qsa_layer_ids,
        index_source_layer_ids=qsa_layer_ids,
        compressed_key_bytes_per_tok=comp_key_bytes,
        sparse_block_size=eff_ratio,
        sparse_topk_blocks=qsa_budget // eff_ratio if qsa_budget > 0 else 0,
        dcp_span="kv_head_group",
        fixed_state_page_bytes=fixed_ring_bytes,
        indexer_kv_heads=indexer_kv_heads,
    )


def _parse_binary_layer_mask(
    raw_freq: object,
    num_layers: int,
    key_name: str,
) -> tuple[bool, ...]:
    """Validate and convert a per-layer bool or 0/1 sequence to booleans."""
    seq = _as_sequence(raw_freq)
    if seq is None:
        msg = f"Expected sequence for {key_name}, got {raw_freq!r}"
        raise ValueError(msg)
    if len(seq) != num_layers:
        msg = f"{key_name} length {len(seq)} != num_hidden_layers {num_layers}"
        raise ValueError(msg)
    mask: list[bool] = []
    for item in seq:
        if isinstance(item, bool):
            mask.append(item)
            continue
        if isinstance(item, int) and item in (0, 1):
            mask.append(item == 1)
            continue
        if isinstance(item, str) and item.strip() in ("0", "1"):
            mask.append(item.strip() == "1")
            continue
        msg = f"{key_name} entries must be 0 or 1, got {item!r}"
        raise ValueError(msg)
    return tuple(mask)


def _parse_sparse_attention_freq(
    raw_freq: object,
    num_layers: int,
) -> tuple[bool, ...]:
    """Validate and parse per-layer sparse_attention_freq flags to booleans."""
    return _parse_binary_layer_mask(raw_freq, num_layers, "sparse_attention_freq")


def _resolve_msa_sparse_mask(
    sparse_cfg: Mapping[str, object],
    num_layers: int,
) -> tuple[bool, ...]:
    """Resolve and validate per-layer MSA mask when use_sparse_attention=True."""
    raw_freq = sparse_cfg.get("sparse_attention_freq")
    if raw_freq is None:
        return (True,) * num_layers
    sparse_mask = _parse_sparse_attention_freq(raw_freq, num_layers)
    if not any(sparse_mask):
        msg = (
            "use_sparse_attention=True requires at least one enabled "
            "layer in sparse_attention_freq"
        )
        raise ValueError(msg)
    return sparse_mask


def _require_msa_pos_int(sparse_cfg: Mapping[str, object], key: str) -> int:
    """Require a strictly positive integer field in MSA sparse_attention_config."""
    raw_val = sparse_cfg.get(key)
    if raw_val is None:
        msg = f"MSA sparse_attention_config requires positive '{key}'"
        raise UnsupportedArchitectureError(msg)
    val = _require_int_field(raw_val, key, min_value=0)
    if val <= 0:
        msg = f"MSA sparse_attention_config requires positive '{key}'"
        raise UnsupportedArchitectureError(msg)
    return val


def _resolve_msa_layer_mask(
    text_config: Mapping[str, object],
    sparse_cfg: Mapping[str, object],
    num_layers: int,
) -> tuple[bool, ...]:
    """Reconcile sparse_attention_freq with explicit layer_types when present."""
    raw_layer_types = _as_sequence(text_config.get("layer_types"))
    has_freq = sparse_cfg.get("sparse_attention_freq") is not None
    if raw_layer_types is None:
        return _resolve_msa_sparse_mask(sparse_cfg, num_layers)
    if len(raw_layer_types) != num_layers:
        msg = (
            f"layer_types length {len(raw_layer_types)} "
            f"!= num_hidden_layers {num_layers}"
        )
        raise ValueError(msg)
    tokens = tuple(str(tok) for tok in raw_layer_types)
    has_sparse_tok = "sparse_gqa" in tokens
    if not has_freq:
        mask = tuple(
            (tok == "sparse_gqa") if has_sparse_tok else (tok in _MSA_GQA_LAYER_TOKENS)
            for tok in tokens
        )
        if not any(mask):
            msg = (
                "use_sparse_attention=True requires at least one enabled "
                "layer in layer_types"
            )
            raise ValueError(msg)
        return mask
    sparse_mask = _resolve_msa_sparse_mask(sparse_cfg, num_layers)
    if has_sparse_tok:
        if tuple(tok == "sparse_gqa" for tok in tokens) != sparse_mask:
            msg = "sparse_attention_freq conflicts with explicit layer_types"
            raise ValueError(msg)
    elif any(
        enabled and tok not in _MSA_GQA_LAYER_TOKENS
        for enabled, tok in zip(sparse_mask, tokens, strict=True)
    ):
        msg = "sparse_attention_freq conflicts with explicit layer_types"
        raise ValueError(msg)
    return sparse_mask


def _validate_msa_disable_index_value(
    sparse_cfg: Mapping[str, object],
    sparse_mask: tuple[bool, ...],
    num_layers: int,
) -> None:
    """Require sparse_disable_index_value=1 on every enabled MSA layer."""
    raw_disable_iv = sparse_cfg.get("sparse_disable_index_value")
    if raw_disable_iv is None:
        return
    is_seq = False
    if isinstance(raw_disable_iv, bool):
        disable_flags: tuple[bool, ...] = (raw_disable_iv,)
    elif type(raw_disable_iv) is int and raw_disable_iv in (0, 1):
        disable_flags = (raw_disable_iv == 1,)
    elif _as_sequence(raw_disable_iv) is not None:
        disable_flags = _parse_binary_layer_mask(
            raw_disable_iv, num_layers, "sparse_disable_index_value"
        )
        is_seq = True
    else:
        msg = (
            "sparse_disable_index_value must be a boolean, 0/1 integer, "
            f"or sequence of 0/1 flags, got {raw_disable_iv!r}"
        )
        raise ValueError(msg)
    active_disabled = (
        all(
            flag
            for flag, enabled in zip(disable_flags, sparse_mask, strict=True)
            if enabled
        )
        if is_seq
        else all(disable_flags)
    )
    if not active_disabled:
        msg = "MSA sparse_disable_index_value=0 (stored index values) is not modeled"
        raise UnsupportedArchitectureError(msg)


def _resolve_msa_sparse_attn(
    text_config: Mapping[str, object],
    num_layers: int,
) -> tuple[SparseAttnSpec | None, int, int]:
    """Parse sparse_attention_config into (SparseAttnSpec, index_heads, index_dim)."""
    sparse_cfg = _require_optional_mapping(
        text_config.get("sparse_attention_config"), "sparse_attention_config"
    )
    raw_use_sparse = sparse_cfg.get("use_sparse_attention")
    use_sparse = (
        _parse_strict_bool(raw_use_sparse, "use_sparse_attention")
        if raw_use_sparse is not None
        else False
    )
    if not sparse_cfg or not use_sparse:
        return None, 0, 0
    sparse_mask = _resolve_msa_layer_mask(text_config, sparse_cfg, num_layers)
    sparse_ids = tuple(idx for idx, enabled in enumerate(sparse_mask) if enabled)

    index_heads = _require_msa_pos_int(sparse_cfg, "sparse_num_index_heads")
    index_dim = _require_msa_pos_int(sparse_cfg, "sparse_index_dim")
    block_size = _require_msa_pos_int(sparse_cfg, "sparse_block_size")
    topk_blocks = _require_msa_pos_int(sparse_cfg, "sparse_topk_blocks")
    _validate_msa_disable_index_value(sparse_cfg, sparse_mask, num_layers)
    raw_score_type = sparse_cfg.get("sparse_score_type")
    if raw_score_type is not None:
        score_norm = str(raw_score_type).strip().lower()
        if score_norm not in ("max", "mean", "sum", "dot"):
            msg = f"Unsupported MSA sparse_score_type {raw_score_type!r}"
            raise UnsupportedArchitectureError(msg)
    local_block = _resolve_non_negative_int(
        sparse_cfg, "sparse_local_block"
    ) + _resolve_non_negative_int(sparse_cfg, "sparse_init_block")
    spec = SparseAttnSpec(
        kind="msa",
        kv_source_layer_ids=sparse_ids,
        index_source_layer_ids=sparse_ids,
        sparse_block_size=block_size,
        sparse_topk_blocks=topk_blocks,
        sparse_local_block=local_block,
        dcp_span="tp",
        index_cache_sharded=False,
    )
    return spec, index_heads, index_dim


def _validate_modeled_attention_variants(
    text_config: Mapping[str, object],
    *,
    allow_csa2: bool = False,
) -> None:
    """Fail closed on unmodeled LoRA output projections or SWA-only DSA configs."""
    raw_layer_types = _as_sequence(text_config.get("layer_types"))
    if (
        raw_layer_types is not None
        and not allow_csa2
        and any(str(tok) == "csa2" for tok in raw_layer_types)
    ):
        msg = "CSA2 layer token ('csa2') is only supported for CSA2 models"
        raise UnsupportedArchitectureError(msg)
    if _is_csa2_config(text_config):
        if not allow_csa2:
            msg = (
                "CSA2 sparse attention keys (kv_source_layer_ids / "
                "index_source_layer_ids) are only supported for CSA2 models"
            )
            raise UnsupportedArchitectureError(msg)
        raw_layers = text_config.get("num_hidden_layers")
        num_layers = (
            _require_int_field(raw_layers, "num_hidden_layers", min_value=1)
            if raw_layers is not None
            else 0
        )
        kv_sources = _parse_layer_id_tuple(
            text_config.get("kv_source_layer_ids"), "kv_source_layer_ids", num_layers
        )
        index_sources = _parse_layer_id_tuple(
            text_config.get("index_source_layer_ids"),
            "index_source_layer_ids",
            num_layers,
        )
        if not kv_sources and not index_sources:
            msg = (
                "CSA2 config must declare non-empty kv_source_layer_ids or "
                "index_source_layer_ids"
            )
            raise ValueError(msg)
        return
    if _as_int(text_config.get("o_lora_rank")) > 0:
        msg = "Non-zero o_lora_rank attention output projection is not modeled"
        raise UnsupportedArchitectureError(msg)
    sliding_window = _as_int(text_config.get("sliding_window"))
    index_topk = _as_int(text_config.get("index_topk"))
    kv_lora_rank = _as_int(text_config.get("kv_lora_rank"))
    if sliding_window > 0 and index_topk > 0 and kv_lora_rank <= 0:
        msg = (
            "Hybrid sliding_window + index_topk without kv_lora_rank > 0 is not modeled"
        )
        raise UnsupportedArchitectureError(msg)


def _validate_no_reward_heads(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
) -> None:
    """Fail closed when positive num_reward_heads is declared in config."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    for scope in scopes:
        raw_heads = scope.get("num_reward_heads")
        if raw_heads is not None:
            num_heads = _require_int_field(raw_heads, "num_reward_heads", min_value=0)
            if num_heads > 0:
                msg = (
                    f"Positive num_reward_heads={raw_heads!r} adds unmodeled reward "
                    "head weights and compute"
                )
                raise UnsupportedArchitectureError(msg)


_ENABLED_OUTPUT_GATE_TYPES: frozenset[str] = frozenset(
    {"sigmoid", "silu", "gelu", "tanh", "relu"}
)
_DISABLED_OUTPUT_GATE_TYPES: frozenset[str] = frozenset({"", "none", "off", "false"})


def _parse_output_gate_type(raw_gate_type: object) -> bool | None:
    """Parse optional output_gate_type against explicit enabled/disabled tokens."""
    if raw_gate_type is None:
        return None
    if not isinstance(raw_gate_type, str):
        msg = f"output_gate_type must be a string, got {raw_gate_type!r}"
        raise TypeError(msg)
    gate_norm = raw_gate_type.strip().lower()
    if gate_norm in _ENABLED_OUTPUT_GATE_TYPES:
        return True
    if gate_norm in _DISABLED_OUTPUT_GATE_TYPES:
        return False
    msg = f"Unsupported output_gate_type {raw_gate_type!r}; fails closed"
    raise ValueError(msg)


def _resolve_attn_output_gate(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
) -> bool:
    """Resolve whether attention output gating is enabled in text or root config."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    explicit_gate: bool | None = None
    for scope in scopes:
        scope_flags: dict[str, bool] = {}
        for key in ("attn_output_gate", "attention_output_gate"):
            val = scope.get(key)
            if val is not None:
                bool_val = _parse_strict_bool(val, key)
                if scope_flags and bool_val not in scope_flags.values():
                    msg = (
                        "Conflicting attention output gate flags across "
                        f"aliases: {scope_flags} vs {key}={bool_val}"
                    )
                    raise ValueError(msg)
                scope_flags[key] = bool_val
        if explicit_gate is None and scope_flags:
            explicit_gate = next(iter(scope_flags.values()))
    raw_gate_type = _first_non_none(scopes, "output_gate_type")
    gate_type_enabled = _parse_output_gate_type(raw_gate_type)
    if explicit_gate is False and gate_type_enabled is True:
        msg = (
            "Conflicting attention output gate flags: explicit False "
            f"with output_gate_type={raw_gate_type!r}"
        )
        raise ValueError(msg)
    if explicit_gate is not None:
        return explicit_gate
    return bool(gate_type_enabled)


def _validate_layer_types(text_cfg: Mapping[str, object], *, has_gdn: bool) -> None:
    """Validate optional hybrid_override_pattern and layer_types declarations."""
    hybrid_pattern = text_cfg.get("hybrid_override_pattern")
    if isinstance(hybrid_pattern, str):
        pattern_text = hybrid_pattern.strip()
        if any(ch not in HYBRID_PATTERN_MAP for ch in pattern_text):
            msg = f"Unsupported hybrid_override_pattern tokens in {pattern_text!r}"
            raise UnsupportedArchitectureError(msg)

    raw_types = _as_sequence(text_cfg.get("layer_types"))
    if raw_types is None:
        return
    for layer_tok in raw_types:
        layer_kind = str(layer_tok)
        if layer_kind not in VALID_LAYER_TOKENS:
            msg = (
                f"Unknown layer_type {layer_kind!r}; supported tokens: "
                f"{sorted(VALID_LAYER_TOKENS)}"
            )
            raise UnsupportedArchitectureError(msg)
        if layer_kind == "mamba" and not has_gdn:
            msg = "Layer token 'mamba' requires GDN/KDA head dimensions"
            raise UnsupportedArchitectureError(msg)


def _supported_repos_summary() -> str:
    """Format canonical supported HF repos for actionable fail-closed errors."""
    repos = [repo for spec in SUPPORTED_MODELS.values() for repo in spec.hf_repos]
    return ", ".join(repos)


def _normalize_hf_repo_ref(model_ref: str | None) -> str | None:
    """Extract normalized ``org/repo`` when ``model_ref`` looks like an HF repo."""
    if not model_ref:
        return None
    cleaned = model_ref.strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    parts = [part for part in cleaned.split("/") if part]
    min_repo_parts = 2
    if len(parts) == min_repo_parts and not cleaned.startswith((".", "/", "~")):
        return f"{parts[0]}/{parts[1]}"
    return None


def _resolve_architectures(
    config: Mapping[str, object],
    text_cfg: Mapping[str, object],
) -> tuple[str, ...]:
    """Read and normalize HuggingFace ``architectures`` across root and text_config."""
    scopes = (config, text_cfg) if text_cfg is not config else (config,)
    found: list[str] = []
    for scope in scopes:
        if "architectures" in scope:
            raw = _as_sequence(scope["architectures"])
            if raw is not None:
                found.extend(str(item) for item in raw if str(item))
    return tuple(dict.fromkeys(found))


def _is_prime(value: int) -> bool:
    """Return True when integer ``value`` is prime."""
    min_prime = 2
    if value < min_prime:
        return False
    if value % min_prime == 0:
        return value == min_prime
    return all(value % d != 0 for d in range(3, math.isqrt(value) + 1, 2))


def _ngram_head_vocab_sizes(
    vocab_base: int,
    ngram_heads: int,
    layer_count: int,
) -> list[int]:
    """Return prime-sized n-gram head vocabularies starting at ``vocab_base``."""
    sizes: list[int] = []
    candidate = max(1, vocab_base - 1)
    for _ in range(layer_count * ngram_heads):
        candidate += 1
        while not _is_prime(candidate):
            candidate += 1
        sizes.append(candidate)
    return sizes


def _resolve_engram_host_tables(
    text_config: Mapping[str, object],
    num_layers: int,
    hidden: int,
    hc_mult: int,
) -> tuple[HostTableSpec, ...]:
    """Parse Engram host-offloadable embedding tables and dense projections."""
    layer_ids = _parse_layer_id_tuple(
        text_config.get("engram_layer_ids"), "engram_layer_ids", num_layers
    )
    if not layer_ids:
        return ()
    raw_counts = _as_sequence(text_config.get("engram_num_embeddings"))
    if raw_counts is None or len(raw_counts) != len(layer_ids):
        msg = (
            "engram_num_embeddings length must match engram_layer_ids "
            f"({len(layer_ids)})"
        )
        raise ValueError(msg)
    engram_head_dim = _require_int_field(
        text_config.get("engram_head_dim"), "engram_head_dim", min_value=1
    )
    engram_n_heads = _require_int_field(
        text_config.get("engram_n_heads"), "engram_n_heads", min_value=1
    )
    max_ngram_size = _require_int_field(
        text_config.get("engram_max_ngram_size"),
        "engram_max_ngram_size",
        min_value=2,
    )
    ngram_orders = max_ngram_size - 1
    proj_width = ngram_orders * engram_n_heads * engram_head_dim
    h2d_per_layer = float(proj_width) * FP8_UE8M0_BYTES
    dense_proj_per_layer = (hc_mult + 1) * hidden * proj_width
    tables: list[HostTableSpec] = []
    paired = sorted(zip(layer_ids, raw_counts, strict=True), key=lambda pair: pair[0])
    for layer_id, raw_rows in paired:
        num_rows = _require_int_field(raw_rows, "engram_num_embeddings", min_value=1)
        tables.append(
            HostTableSpec(
                name=f"engram_l{layer_id}",
                layer_ids=(layer_id,),
                elem_count=num_rows * engram_head_dim,
                scale_ratio=0.0,
                fixed_elem_bytes=FP8_UE8M0_BYTES,
                table_dtype_role="w_dense",
                dense_proj_dtype_role="w_dense",
                default_hbm_resident=False,
                shard_axis="dp_local",
                h2d_bytes_per_tok=h2d_per_layer,
                h2d_elems_per_tok=float(proj_width),
                dense_proj_params=dense_proj_per_layer,
            )
        )
    return tuple(tables)


def _resolve_ple_dim(scopes: tuple[Mapping[str, object], ...]) -> int:
    """Resolve PLE embedding dim across scopes, rejecting negative or conflicting."""
    ple_aliases = ("per_layer_input_dim", "ple_dim", "ple_embed_dim")
    resolved: int | None = None
    for scope in scopes:
        raw_val = _first_present(scope, *ple_aliases)
        if raw_val is None:
            continue
        val = _require_int_field(raw_val, "ple_embed_dim", min_value=0)
        if val > 0:
            if resolved is not None and val != resolved:
                msg = (
                    f"Conflicting PLE embedding dim across config scopes: "
                    f"{resolved} vs {val}"
                )
                raise ValueError(msg)
            resolved = val
    return resolved or 0


def _resolve_ple_layer_ids(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
) -> tuple[int, ...]:
    """Read 1-based HF ``ple_layer_ids`` and convert to 0-based layer indices."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw = _first_non_none(scopes, "ple_layer_ids")
    if raw is None:
        return ()
    seq = _as_sequence(raw)
    if seq is None:
        msg = f"ple_layer_ids must be a sequence of 1-based layer indices, got {raw!r}"
        raise ValueError(msg)
    zero_based: list[int] = []
    for item in seq:
        one_based = _require_int_field(item, "ple_layer_ids", min_value=1)
        if one_based > num_layers:
            msg = f"ple_layer_ids entry {item!r} out of 1-based range [1, {num_layers}]"
            raise ValueError(msg)
        idx = one_based - 1
        if idx in zero_based:
            msg = f"Duplicate ple_layer_ids entry {item!r}"
            raise ValueError(msg)
        zero_based.append(idx)
    return tuple(sorted(zero_based))


def _resolve_ple_host_tables(
    scopes: tuple[Mapping[str, object], ...],
    ple_layer_ids: tuple[int, ...],
    dims: tuple[int, int, int],
) -> tuple[HostTableSpec, ...]:
    """Build HostTableSpec entries when config declares n-gram PLE tables."""
    hidden, hc_mult, ple_dim = dims
    raw_ngram_size = _first_non_none(scopes, "ngram_size")
    raw_heads_per_ngram = _first_non_none(scopes, "heads_per_ngram")
    raw_vocab_base = _first_non_none(scopes, "ngram_vocab_size_base")
    raw_row_divisor = _first_non_none(scopes, "make_ngram_vocab_size_divisible_by")
    raw_conv_kernel = _first_non_none(scopes, "ple_conv_kernel_size")
    raw_split_parts = _first_non_none(scopes, "split_ngram_parts")
    if raw_split_parts is not None:
        _require_int_field(raw_split_parts, "split_ngram_parts", min_value=1)
    row_divisor = (
        _require_int_field(
            raw_row_divisor, "make_ngram_vocab_size_divisible_by", min_value=1
        )
        if raw_row_divisor is not None
        else 1
    )
    ple_conv_kernel = (
        _require_int_field(raw_conv_kernel, "ple_conv_kernel_size", min_value=0)
        if raw_conv_kernel is not None
        else 0
    )
    if (
        raw_ngram_size is None
        and raw_heads_per_ngram is None
        and raw_vocab_base is None
    ):
        return ()
    ngram_size = _require_int_field(raw_ngram_size, "ngram_size", min_value=2)
    heads_per_ngram = _require_int_field(
        raw_heads_per_ngram, "heads_per_ngram", min_value=1
    )
    vocab_base = _require_int_field(
        raw_vocab_base, "ngram_vocab_size_base", min_value=1
    )
    eff_ple_dim = ple_dim if ple_dim > 0 else hidden
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    if eff_ple_dim % ngram_heads != 0:
        msg = (
            f"ple_embed_dim ({eff_ple_dim}) must be divisible by "
            f"{ngram_heads} n-gram heads"
        )
        raise ValueError(msg)
    if not ple_layer_ids:
        return ()
    shard_dim = eff_ple_dim // ngram_heads
    n_ple_layers = len(ple_layer_ids)
    all_primes = _ngram_head_vocab_sizes(vocab_base, ngram_heads, n_ple_layers)
    total_rows = 0
    for layer_rank in range(n_ple_layers):
        layer_sum = sum(
            all_primes[layer_rank * ngram_heads : (layer_rank + 1) * ngram_heads]
        )
        total_rows += math.ceil(layer_sum / row_divisor) * row_divisor
    hc_hidden = hidden * max(1, hc_mult)
    conv_params = hc_hidden * ple_conv_kernel
    dense_proj_per_layer = eff_ple_dim * (hc_hidden + hidden) + conv_params
    state_per_layer = (
        float(max(0, ple_conv_kernel - 1) * ngram_size * hc_hidden) * BF16_BYTES
    )
    return (
        HostTableSpec(
            name="ple",
            layer_ids=ple_layer_ids,
            elem_count=total_rows * shard_dim,
            fixed_elem_bytes=FP8_BYTES,
            dense_proj_dtype_role="w_dense",
            default_hbm_resident=False,
            shard_axis="tp",
            h2d_bytes_per_tok=0.0,
            h2d_elems_per_tok=float(n_ple_layers * eff_ple_dim),
            state_bytes_per_req=float(n_ple_layers) * state_per_layer,
            dense_proj_params=n_ple_layers * dense_proj_per_layer,
        ),
    )


def _parse_dspark_targets(
    raw_targets: object,
    num_layers: int,
) -> tuple[int, ...]:
    """Parse and validate unique 0-based DSpark target layer IDs."""
    if raw_targets is None:
        return ()
    if _as_sequence(raw_targets) is None:
        msg = (
            "dspark_target_layer_ids must be a sequence of layer indices, "
            f"got {raw_targets!r}"
        )
        raise ValueError(msg)
    target_ids = _parse_layer_id_tuple(
        raw_targets, "dspark_target_layer_ids", num_layers
    )
    if not target_ids:
        msg = "dspark_target_layer_ids must be non-empty when specified"
        raise ValueError(msg)
    return target_ids


def _resolve_inline_dspark_spec(
    text_config: Mapping[str, object],
    layer_types: tuple[str, ...],
    dims: tuple[int, int, int, int, int],
) -> DraftSpec | None:
    """Parse inline DSpark draft metadata declared directly on text_config."""
    raw_block = text_config.get("dspark_block_size")
    raw_experts = text_config.get("dspark_n_routed_experts")
    raw_top_k = text_config.get("dspark_num_experts_per_tok")
    raw_targets = text_config.get("dspark_target_layer_ids")
    raw_markov = text_config.get("dspark_markov_rank")
    raw_use_dense = text_config.get("dspark_use_dense_ffn")
    raw_ffn_hidden = text_config.get("dspark_ffn_hidden_size")
    if all(
        val is None
        for val in (
            raw_block,
            raw_experts,
            raw_top_k,
            raw_targets,
            raw_markov,
            raw_use_dense,
            raw_ffn_hidden,
        )
    ):
        return None
    mtp_layers, moe_inter, shared_inter, dense_inter, sliding_window = dims
    if mtp_layers <= 0:
        msg = (
            "Inline DSpark draft keys require positive num_nextn_predict_layers "
            f"or mtp_num_hidden_layers, got {mtp_layers}"
        )
        raise ValueError(msg)
    block_size = (
        _require_int_field(raw_block, "dspark_block_size", min_value=1)
        if raw_block is not None
        else 1
    )
    target_ids = _parse_dspark_targets(raw_targets, len(layer_types))
    use_dense = (
        _parse_strict_bool(raw_use_dense, "dspark_use_dense_ffn")
        if raw_use_dense is not None
        else False
    )
    draft_experts = (
        0
        if use_dense
        else (
            _require_int_field(raw_experts, "dspark_n_routed_experts", min_value=0)
            if raw_experts is not None
            else 0
        )
    )
    draft_top_k = (
        0
        if use_dense
        else (
            _require_int_field(raw_top_k, "dspark_num_experts_per_tok", min_value=0)
            if raw_top_k is not None
            else 0
        )
    )
    if draft_top_k > draft_experts:
        msg = (
            "Inline DSpark dspark_num_experts_per_tok "
            f"({draft_top_k}) cannot exceed dspark_n_routed_experts ({draft_experts})"
        )
        raise ValueError(msg)
    if draft_experts > 0 and draft_top_k <= 0:
        msg = (
            "Inline DSpark MoE requires positive dspark_num_experts_per_tok "
            f"when dspark_n_routed_experts={draft_experts}, got {draft_top_k}"
        )
        raise ValueError(msg)
    draft_dense_inter = 0
    if use_dense:
        draft_dense_inter = (
            _require_int_field(raw_ffn_hidden, "dspark_ffn_hidden_size", min_value=1)
            if raw_ffn_hidden is not None
            else dense_inter
        )
    elif raw_ffn_hidden is not None:
        draft_dense_inter = _require_int_field(
            raw_ffn_hidden, "dspark_ffn_hidden_size", min_value=1
        )
    if draft_experts == 0 and draft_dense_inter <= 0:
        msg = (
            "Inline DSpark draft must configure routed MoE experts "
            "(dspark_n_routed_experts) or dense FFN "
            "(dspark_use_dense_ffn / dspark_ffn_hidden_size)"
        )
        raise ValueError(msg)
    markov_rank = (
        _require_int_field(raw_markov, "dspark_markov_rank", min_value=0)
        if raw_markov is not None
        else 0
    )
    layer_kind = (
        "csa2"
        if _is_csa2_config(text_config)
        else (layer_types[0] if layer_types else "full_attention")
    )
    return DraftSpec(
        kind="dspark",
        num_layers=mtp_layers,
        layer_kind=layer_kind,
        num_experts=draft_experts,
        top_k=draft_top_k,
        moe_inter=moe_inter if draft_experts > 0 else 0,
        shared_inter=shared_inter if draft_experts > 0 else 0,
        dense_inter=draft_dense_inter,
        sliding_window=sliding_window,
        block_size=block_size,
        fc_in_mult=len(target_ids) if target_ids else 1,
        markov_rank=markov_rank,
    )


_VALID_MTP_LAYER_TYPES: frozenset[str] = frozenset(
    {
        "full_attention",
        "indexed_attention",
        "gqa",
        "sliding_attention",
        "swa",
        "mla",
        "dsa",
        "csa2",
    }
)


def _resolve_mtp_layer_kind(
    raw_mtp: Mapping[str, object],
    mtp_layers: int,
    sparse_attn: SparseAttnSpec | None,
) -> str:
    """Resolve and validate the uniform attention layer kind for a nested mtp block."""
    is_qsa = sparse_attn is not None and sparse_attn.kind == "qsa"
    raw_lt_val = raw_mtp.get("layer_types")
    if raw_lt_val is None:
        return "indexed_attention" if is_qsa else "full_attention"
    raw_layer_types = _as_sequence(raw_lt_val)
    if not raw_layer_types:
        msg = f"mtp.layer_types must be a non-empty sequence, got {raw_lt_val!r}"
        raise ValueError(msg)
    resolved_kinds: list[str] = []
    for entry in raw_layer_types:
        if not isinstance(entry, str) or entry not in _VALID_MTP_LAYER_TYPES:
            msg = f"mtp.layer_types contains unsupported entry {entry!r}"
            raise ValueError(msg)
        resolved_kinds.append(
            "indexed_attention"
            if (is_qsa and entry in ("full_attention", "indexed_attention"))
            else entry
        )
    if len(set(resolved_kinds)) > 1:
        msg = (
            "mtp.layer_types must resolve to one uniform attention kind, "
            f"got {tuple(resolved_kinds)!r}"
        )
        raise ValueError(msg)
    if len(raw_layer_types) != mtp_layers:
        msg = (
            f"mtp.layer_types length ({len(raw_layer_types)}) must match "
            f"mtp_layers ({mtp_layers}), got {raw_lt_val!r}"
        )
        raise ValueError(msg)
    return resolved_kinds[0]


def _resolve_mtp_draft_spec(
    scopes: tuple[Mapping[str, object], ...],
    mtp_layers: int,
    sparse_attn: SparseAttnSpec | None,
    ffn_dims: tuple[int, int, int, int, int],
) -> DraftSpec | None:
    """Build DraftSpec(kind='mtp') when config declares a nested ``mtp`` block."""
    raw_mtp = _as_mapping(_first_non_none(scopes, "mtp"))
    if not raw_mtp or not any(key in raw_mtp for key in _MTP_BLOCK_TRIGGER_KEYS):
        return None
    has_top_level_mtp = (
        _first_non_none(
            scopes,
            "num_nextn_predict_layers",
            "mtp_num_hidden_layers",
            "num_mtp_modules",
        )
        is not None
    )
    raw_nested_layers = raw_mtp.get("num_hidden_layers")
    if raw_nested_layers is not None:
        nested_layers = _require_int_field(
            raw_nested_layers, "mtp.num_hidden_layers", min_value=0
        )
        if has_top_level_mtp:
            if nested_layers != mtp_layers:
                msg = (
                    f"Conflicting mtp.num_hidden_layers ({nested_layers}) vs "
                    f"top-level mtp_layers ({mtp_layers})"
                )
                raise ValueError(msg)
        else:
            mtp_layers = nested_layers
    if mtp_layers <= 0:
        return None
    num_experts, top_k, moe_inter, shared_inter, dense_inter = ffn_dims
    layer_kind = _resolve_mtp_layer_kind(raw_mtp, mtp_layers, sparse_attn)
    use_moe = num_experts > 0
    return DraftSpec(
        kind="mtp",
        num_layers=mtp_layers,
        layer_kind=layer_kind,
        num_experts=num_experts if use_moe else 0,
        top_k=top_k if use_moe else 0,
        moe_inter=moe_inter if use_moe else 0,
        shared_inter=shared_inter if use_moe else 0,
        dense_inter=0 if use_moe else dense_inter,
        fc_in_mult=int(DRAFT_PROJECTION_HIDDEN_VECTORS),
        fc_replicated=False,
    )


def _resolve_draft_layer_kind(
    scopes: tuple[Mapping[str, object], ...],
    num_layers: int,
) -> str:
    """Validate and resolve uniform layer_types token for a companion draft config."""
    raw_lt_val = _first_non_none(scopes, "layer_types")
    if raw_lt_val is None:
        return "full_attention"
    raw_layer_types = _as_sequence(raw_lt_val)
    if raw_layer_types is None:
        msg = (
            "Draft config 'layer_types' must be a sequence matching draft "
            f"num_hidden_layers ({num_layers}), got {raw_lt_val!r}"
        )
        raise TypeError(msg)
    layer_toks = [str(item) for item in raw_layer_types]
    for layer_tok in layer_toks:
        if layer_tok not in VALID_LAYER_TOKENS:
            msg = (
                f"Unknown draft layer_type {layer_tok!r}; "
                f"supported tokens: {sorted(VALID_LAYER_TOKENS)}"
            )
            raise UnsupportedArchitectureError(msg)
    if len(set(layer_toks)) > 1:
        msg = "Mixed layer_types in draft config are not modeled"
        raise UnsupportedArchitectureError(msg)
    if len(raw_layer_types) != num_layers:
        msg = (
            "Draft config 'layer_types' must match draft num_hidden_layers "
            f"({num_layers}), got {raw_lt_val!r}"
        )
        raise ValueError(msg)
    return layer_toks[0]


def _resolve_draft_block_size(
    top_scopes: tuple[Mapping[str, object], ...],
) -> int:
    """Validate optional companion draft block size (>= 1)."""
    raw_block_size = _first_non_none(top_scopes, "dspark_block_size", "block_size")
    if raw_block_size is None:
        return 1
    if isinstance(raw_block_size, bool) or not isinstance(raw_block_size, int):
        msg = f"Invalid dspark_block_size: expected int >= 1, got {raw_block_size!r}"
        raise TypeError(msg)
    if raw_block_size < 1:
        msg = f"dspark_block_size must be >= 1, got {raw_block_size}"
        raise ValueError(msg)
    return raw_block_size


def _resolve_draft_moe_params(
    all_scopes: tuple[Mapping[str, object], ...],
    *,
    use_dense: bool,
    dspark_config: Mapping[str, object] | None = None,
) -> tuple[int, int]:
    """Validate and resolve (num_experts, top_k) for companion draft configs."""
    raw_experts = _first_non_none(all_scopes, "dspark_n_routed_experts")
    if raw_experts is None and dspark_config is not None:
        raw_experts = dspark_config.get("n_routed_experts")
    raw_top_k = _first_non_none(all_scopes, "dspark_num_experts_per_tok")
    if raw_top_k is None and dspark_config is not None:
        raw_top_k = dspark_config.get("num_experts_per_tok")
    if use_dense:
        if raw_experts is not None:
            _require_int_field(raw_experts, "dspark_n_routed_experts", min_value=0)
        if raw_top_k is not None:
            _require_int_field(raw_top_k, "dspark_num_experts_per_tok", min_value=0)
        return (0, 0)
    num_experts = (
        _require_int_field(raw_experts, "dspark_n_routed_experts", min_value=0)
        if raw_experts is not None
        else 0
    )
    top_k = (
        _require_int_field(raw_top_k, "dspark_num_experts_per_tok", min_value=0)
        if raw_top_k is not None
        else 0
    )
    if num_experts > 0 and (top_k <= 0 or top_k > num_experts):
        msg = (
            f"Draft MoE requires 0 < top_k <= num_experts ({num_experts}), got {top_k}"
        )
        raise ValueError(msg)
    if num_experts == 0 and top_k > 0:
        msg = f"Draft top_k={top_k} requires positive dspark_n_routed_experts"
        raise ValueError(msg)
    return (num_experts, top_k)


def _draft_kv_lookup_scopes(
    draft_config: Mapping[str, object] | None,
    target_scopes: Sequence[Mapping[str, object]] = (),
) -> tuple[Mapping[str, object], ...]:
    """Return ordered deduplicated mappings searched for ``draft_kv_dtype``."""
    if draft_config is None:
        return _dedup_mappings(*target_scopes)
    draft_text = _as_mapping(draft_config.get("text_config")) or draft_config
    draft_pair = _dedup_mappings(draft_text, draft_config)
    dspark_cfg = _as_mapping(_first_non_none(draft_pair, "dspark_config"))
    dflash_cfg = _as_mapping(_first_non_none(draft_pair, "dflash_config"))
    return _dedup_mappings(*draft_pair, dspark_cfg, dflash_cfg, *target_scopes)


def resolve_draft_kv_dtype(
    kv_scopes: Sequence[Mapping[str, object]],
    draft_archs: Sequence[str] = (),
) -> tuple[str | None, Literal["draft_config", "arch_default", "default"]]:
    """Resolve config-level draft KV cache dtype and provenance over scopes."""
    raw_draft_kv = _first_non_none(kv_scopes, "draft_kv_dtype")
    if raw_draft_kv is not None:
        if not isinstance(raw_draft_kv, str):
            msg = f"draft_kv_dtype must be a string, got {raw_draft_kv!r}"
            raise ValueError(msg)
        norm = raw_draft_kv.strip().lower()
        if not norm:
            msg = f"draft_kv_dtype cannot be empty, got {raw_draft_kv!r}"
            raise ValueError(msg)
        if norm not in KV_DTYPE_BYTES:
            supported = sorted(KV_DTYPE_BYTES)
            msg = f"Unknown draft_kv_dtype {raw_draft_kv!r}; supported: {supported}"
            raise ValueError(msg)
        return norm, "draft_config"
    if "DSparkMiniMaxDraftModel" in draft_archs:
        return "fp8", "arch_default"
    return None, "default"


def _resolve_draft_kv_flags(
    all_scopes: tuple[Mapping[str, object], ...],
    draft_archs: tuple[str, ...],
    *,
    kv_scopes: Sequence[Mapping[str, object]] | None = None,
) -> tuple[str, bool, bool]:
    """Resolve (draft_kv_dtype, skip_draft_kv_on_offload, single_row_lm_head_verify)."""
    is_minimax_draft = "DSparkMiniMaxDraftModel" in draft_archs
    resolved_kv, _ = resolve_draft_kv_dtype(
        all_scopes if kv_scopes is None else kv_scopes, draft_archs
    )
    draft_kv_dtype = resolved_kv or ""
    raw_skip_offload = _first_non_none(all_scopes, "skip_draft_kv_on_offload")
    skip_offload = (
        _parse_strict_bool(raw_skip_offload, "skip_draft_kv_on_offload")
        if raw_skip_offload is not None
        else is_minimax_draft
    )
    raw_single_row = _first_non_none(all_scopes, "single_row_lm_head_verify")
    single_row = (
        _parse_strict_bool(raw_single_row, "single_row_lm_head_verify")
        if raw_single_row is not None
        else is_minimax_draft
    )
    return draft_kv_dtype, skip_offload, single_row


def _resolve_draft_kind(
    draft_archs: tuple[str, ...],
    all_scopes: tuple[Mapping[str, object], ...],
    dflash_cfg: Mapping[str, object] | None,
    dspark_cfg: Mapping[str, object] | None,
) -> Literal["dspark", "mtp"]:
    """Derive draft execution kind from markers, architectures, or model_type."""
    arch_tokens = tuple(arch.lower() for arch in draft_archs)
    raw_model_type = _first_non_none(all_scopes[:2], "model_type")
    model_type = (
        str(raw_model_type).strip().lower() if raw_model_type is not None else ""
    )
    has_dspark_markers = bool(dflash_cfg or dspark_cfg) or any(
        any(key.startswith("dspark_") for key in scope) for scope in all_scopes if scope
    )
    if (
        has_dspark_markers
        or any("dspark" in tok or "dflash" in tok for tok in arch_tokens)
        or "dspark" in model_type
        or "dflash" in model_type
    ):
        return "dspark"
    if (
        any("eagle" in tok or "mtp" in tok for tok in arch_tokens)
        or "eagle" in model_type
        or "mtp" in model_type
    ):
        return "mtp"
    if arch_tokens or model_type:
        msg = (
            "Unsupported draft architecture or model_type "
            f"(architectures={draft_archs!r}, model_type={model_type!r}); "
            "expected DSpark/DFlash or EAGLE/MTP"
        )
        raise UnsupportedArchitectureError(msg)
    msg = (
        "Draft config must declare a supported DSpark/DFlash or EAGLE/MTP "
        "architecture, model_type, or dspark_*/dflash_config block"
    )
    raise UnsupportedArchitectureError(msg)


def _read_optional_int(
    scopes: tuple[Mapping[str, object], ...],
    key: str,
    *,
    min_value: int = 1,
) -> int | None:
    """Read and validate an optional integer field across config scopes."""
    raw_val = _first_non_none(scopes, key)
    if raw_val is None:
        return None
    return _require_int_field(raw_val, key, min_value=min_value)


def _validate_draft_markov_head_type(
    dspark_scopes: tuple[Mapping[str, object], ...],
) -> None:
    """Ensure all present markov_head_type aliases match and equal 'vanilla'."""
    seen: list[tuple[str, object, object]] = []
    for key, raw_val in _iter_scope_values(
        dspark_scopes, ("dspark_markov_head_type", "markov_head_type")
    ):
        norm: object = (
            raw_val.strip().lower()
            if isinstance(raw_val, str)
            else (type(raw_val).__name__, raw_val)
        )
        seen.append((key, norm, raw_val))
    if not seen:
        return
    first_key, first_norm, first_raw = seen[0]
    if any(norm != first_norm for _, norm, _ in seen[1:]):
        detail = ", ".join(f"{k}={raw!r}" for k, _, raw in seen)
        msg = f"Conflicting companion draft markov_head_type aliases: {detail}"
        raise ValueError(msg)
    if first_norm != "vanilla":
        msg = (
            f"Unsupported companion draft {first_key}={first_raw!r}; "
            "only 'vanilla' is modeled"
        )
        raise UnsupportedArchitectureError(msg)


def _validate_dflash_subconfigs(
    dflash_cfgs: tuple[Mapping[str, object], ...],
    *,
    main_num_layers: int,
) -> None:
    """Validate dflash_config.context_source and num_target_layers when set."""
    for dflash_cfg in dflash_cfgs:
        for _, raw_src in _iter_scope_values((dflash_cfg,), ("context_source",)):
            if not isinstance(raw_src, str) or raw_src.strip().lower() != (
                "target_layers"
            ):
                msg = (
                    f"Unsupported dflash_config.context_source={raw_src!r}; "
                    "only 'target_layers' is modeled"
                )
                raise UnsupportedArchitectureError(msg)
        for _, raw_targets in _iter_scope_values((dflash_cfg,), ("num_target_layers",)):
            num_targets = _require_int_field(
                raw_targets, "dflash_config.num_target_layers", min_value=1
            )
            if main_num_layers > 0 and num_targets != main_num_layers:
                msg = (
                    f"dflash_config.num_target_layers ({num_targets}) != "
                    f"main num_hidden_layers ({main_num_layers})"
                )
                raise ValueError(msg)


def _validate_draft_unsupported_flags(
    draft_scopes: tuple[Mapping[str, object], ...],
    dspark_scopes: tuple[Mapping[str, object], ...],
    dflash_cfgs: tuple[Mapping[str, object], ...],
    *,
    main_num_layers: int,
) -> None:
    """Validate companion draft metadata, inherited keys, and fail-closed flags."""
    _validate_draft_markov_head_type(dspark_scopes)
    _validate_false_bool_flags(
        dspark_scopes,
        ("dspark_hybrid_context_fusion", "hybrid_context_fusion"),
        context="companion draft",
    )
    _validate_dflash_subconfigs(dflash_cfgs, main_num_layers=main_num_layers)
    for key, raw_val in _iter_scope_values(
        draft_scopes,
        (
            "enable_confidence_head",
            "confidence_head_with_markov",
            "tie_word_embeddings",
        ),
    ):
        _parse_strict_bool(raw_val, key)
    _validate_false_bool_flags(
        draft_scopes,
        (
            "attn_output_gate",
            "attention_output_gate",
            "use_mtp",
            "is_encoder_decoder",
            "encoder_only",
        ),
        context="companion draft",
    )
    for key, raw_val in _iter_scope_values(draft_scopes, ("output_gate_type",)):
        if _parse_output_gate_type(raw_val):
            msg = f"Unsupported companion draft {key}={raw_val!r}; expected disabled"
            raise UnsupportedArchitectureError(msg)
    for key, raw_val in _iter_scope_values(
        draft_scopes,
        ("num_mtp_modules", "num_nextn_predict_layers", "num_reward_heads"),
    ):
        if _require_int_field(raw_val, key, min_value=0) != 0:
            msg = f"Unsupported companion draft {key}={raw_val!r}; expected 0"
            raise UnsupportedArchitectureError(msg)
    for key, raw_val in _iter_scope_values(draft_scopes, ("sparse_attention_config",)):
        msg = f"Unsupported companion draft {key}={raw_val!r}; expected None"
        raise UnsupportedArchitectureError(msg)
    for key, raw_val in _iter_scope_values(
        draft_scopes, ("vocab_size", "max_position_embeddings")
    ):
        _require_int_field(raw_val, key, min_value=1)


def _resolve_draft_head_dims(dim_scopes: tuple[Mapping[str, object], ...]) -> int:
    """Resolve draft head_dim (falling back to swa_head_dim) and verify variants."""
    draft_head_dim = _read_optional_int(dim_scopes, "head_dim", min_value=1) or 0
    variant_vals: list[tuple[str, int]] = []
    for dim_name in ("v_head_dim", "swa_head_dim", "swa_v_head_dim"):
        for _, raw_val in _iter_scope_values(dim_scopes, (dim_name,)):
            dim_val = _require_int_field(raw_val, dim_name, min_value=1)
            variant_vals.append((dim_name, dim_val))
            if draft_head_dim == 0 and dim_name == "swa_head_dim":
                draft_head_dim = dim_val
    if draft_head_dim > 0:
        for dim_name, dim_val in variant_vals:
            if dim_val != draft_head_dim:
                msg = (
                    f"Companion draft {dim_name}={dim_val} must equal "
                    f"head_dim={draft_head_dim}"
                )
                raise UnsupportedArchitectureError(msg)
    return draft_head_dim


def _resolve_draft_attn_dims(
    all_scopes: tuple[Mapping[str, object], ...],
    *,
    main_hidden: int,
    extra_scopes: tuple[Mapping[str, object], ...] = (),
) -> tuple[int, int, int]:
    """Validate companion draft hidden_size and parse optional attention head dims."""
    draft_hidden = _read_optional_int(all_scopes, "hidden_size", min_value=1) or 0
    if draft_hidden > 0 and main_hidden > 0 and draft_hidden != main_hidden:
        msg = (
            f"Companion draft hidden_size ({draft_hidden}) must match "
            f"main model hidden_size ({main_hidden})"
        )
        raise ValueError(msg)
    draft_heads = (
        _read_optional_int(all_scopes, "num_attention_heads", min_value=1) or 0
    )
    draft_kv_heads = (
        _read_optional_int(all_scopes, "num_key_value_heads", min_value=1) or 0
    )
    dim_scopes = _dedup_mappings(*all_scopes, *extra_scopes)
    draft_head_dim = _resolve_draft_head_dims(dim_scopes)
    if draft_heads > 0 and draft_kv_heads > 0 and draft_heads % draft_kv_heads != 0:
        msg = (
            f"Companion draft num_attention_heads ({draft_heads}) must be divisible "
            f"by num_key_value_heads ({draft_kv_heads})"
        )
        raise ValueError(msg)
    return draft_heads, draft_kv_heads, draft_head_dim


def _resolve_draft_spec(
    draft_config: Mapping[str, object] | None,
    *,
    main_num_layers: int = 0,
    main_hidden: int = 0,
    target_scopes: Sequence[Mapping[str, object]] = (),
) -> DraftSpec | None:
    """Parse an optional companion draft model config JSON into a DraftSpec."""
    if draft_config is None:
        return None
    if not draft_config:
        msg = "Draft config requires positive 'num_hidden_layers'"
        raise ValueError(msg)
    draft_text = (
        _require_optional_mapping(draft_config.get("text_config"), "draft text_config")
        or draft_config
    )
    dflash_cfg = (
        _require_optional_mapping(
            _first_non_none((draft_text, draft_config), "dflash_config"),
            "dflash_config",
        )
        or None
    )
    dspark_cfg = (
        _require_optional_mapping(
            _first_non_none((draft_text, draft_config), "dspark_config"),
            "dspark_config",
        )
        or None
    )
    root_dflash = (
        _require_optional_mapping(draft_config.get("dflash_config"), "dflash_config")
        or None
        if draft_text is not draft_config
        else None
    )
    root_dspark = (
        _require_optional_mapping(draft_config.get("dspark_config"), "dspark_config")
        or None
        if draft_text is not draft_config
        else None
    )
    pair_scopes = _dedup_mappings(draft_text, draft_config)
    all_scopes = _dedup_mappings(draft_text, draft_config, dspark_cfg)
    dspark_scopes = _dedup_mappings(draft_text, draft_config, dspark_cfg, root_dspark)
    dflash_cfgs = _dedup_mappings(dflash_cfg, root_dflash)
    top_scopes = _dedup_mappings(draft_text, dflash_cfg, draft_config)

    def _get_opt_int(
        scopes: tuple[Mapping[str, object], ...],
        key_label: str,
        *keys: str,
        min_value: int = 0,
    ) -> int | None:
        """Read and type-check first non-None integer value across config scopes."""
        raw_val = _first_non_none(scopes, *keys)
        if raw_val is None:
            return None
        return _require_int_field(raw_val, key_label, min_value=min_value)

    num_layer_scopes = _dedup_mappings(dflash_cfg, draft_text, draft_config)
    num_layers = _get_opt_int(
        num_layer_scopes, "num_hidden_layers", "num_hidden_layers", min_value=1
    )
    if num_layers is None:
        msg = "Draft config requires positive 'num_hidden_layers'"
        raise ValueError(msg)
    _validate_draft_unsupported_flags(
        pair_scopes, dspark_scopes, dflash_cfgs, main_num_layers=main_num_layers
    )
    targets = _parse_dspark_targets(
        _first_non_none(top_scopes, "dspark_target_layer_ids", "target_layer_ids"),
        main_num_layers,
    )
    raw_use_dense = _first_non_none(all_scopes, "dspark_use_dense_ffn", "use_dense_ffn")
    use_dense = (
        _parse_strict_bool(raw_use_dense, "dspark_use_dense_ffn")
        if raw_use_dense is not None
        else False
    )
    layer_scopes = tuple(
        scope for scope in (draft_text, dflash_cfg, draft_config) if scope is not None
    )
    layer_kind = _resolve_draft_layer_kind(layer_scopes, num_layers)
    block_size = _resolve_draft_block_size(top_scopes)
    num_experts, top_k = _resolve_draft_moe_params(
        all_scopes, use_dense=use_dense, dspark_config=dspark_cfg
    )
    ffn_keys = (
        "dspark_ffn_hidden_size",
        "ffn_hidden_size",
        "dense_intermediate_size",
        "intermediate_size",
    )
    dense_inter = (
        _get_opt_int(all_scopes, "dspark_ffn_hidden_size", *ffn_keys, min_value=0) or 0
    )
    moe_inter = (
        _get_opt_int(
            all_scopes,
            "moe_intermediate_size",
            "moe_intermediate_size",
            "latent_moe_dim",
            min_value=0,
        )
        or 0
    )
    shared_inter = _get_opt_int(
        all_scopes,
        "shared_expert_intermediate_size",
        "shared_expert_intermediate_size",
        "shared_intermediate_size",
        min_value=0,
    )
    num_shared = _get_opt_int(
        all_scopes,
        "n_shared_experts",
        "n_shared_experts",
        "num_shared_experts",
        min_value=0,
    )
    if shared_inter is None and num_shared is not None:
        if num_shared == 0:
            shared_inter = 0
        elif moe_inter > 0:
            shared_inter = num_shared * moe_inter
    markov_rank = (
        _get_opt_int(
            all_scopes,
            "dspark_markov_rank",
            "dspark_markov_rank",
            "markov_rank",
            min_value=0,
        )
        or 0
    )
    raw_sw = _first_non_none(top_scopes, "sliding_window")
    draft_sw: int | None = (
        _require_int_field(raw_sw, "sliding_window", min_value=0)
        if raw_sw is not None
        else (0 if layer_kind in ("full_attention", "gqa", "mla", "dsa") else None)
    )
    draft_heads, draft_kv_heads, draft_head_dim = _resolve_draft_attn_dims(
        all_scopes, main_hidden=main_hidden, extra_scopes=dflash_cfgs
    )
    draft_archs = _resolve_architectures(draft_config, draft_text)
    draft_kv_dtype, skip_offload, single_row = _resolve_draft_kv_flags(
        all_scopes,
        draft_archs,
        kv_scopes=_draft_kv_lookup_scopes(draft_config, target_scopes),
    )
    draft_kind = _resolve_draft_kind(draft_archs, all_scopes, dflash_cfg, dspark_cfg)
    return DraftSpec(
        kind=draft_kind,
        num_layers=num_layers,
        layer_kind=layer_kind,
        num_experts=num_experts,
        top_k=top_k,
        moe_inter=moe_inter if num_experts > 0 else 0,
        shared_inter=shared_inter if num_experts > 0 else None,
        dense_inter=dense_inter if num_experts == 0 else 0,
        sliding_window=draft_sw,
        block_size=block_size,
        fc_in_mult=len(targets) if targets else 1,
        markov_rank=markov_rank,
        draft_kv_dtype=draft_kv_dtype,
        skip_draft_kv_on_offload=skip_offload,
        single_row_lm_head_verify=single_row,
        num_heads=draft_heads,
        num_kv_heads=draft_kv_heads,
        head_dim=draft_head_dim,
        attn_output_gate=False,
    )


def _validate_listed_model_spec(
    spec: ModelSpec,
    model_type: str,
    architectures: tuple[str, ...],
    hf_repo: str | None,
    repo_canonical: str | None,
) -> None:
    """Validate 1:1 repo mapping and causal target architectures for a spec."""
    if hf_repo is not None and repo_canonical is None:
        msg = (
            f"Unlisted HuggingFace repo {hf_repo!r}; fails closed. "
            f"Supported models: {_supported_repos_summary()}"
        )
        raise UnsupportedArchitectureError(msg)
    if repo_canonical is not None and repo_canonical != spec.canonical_id:
        msg = (
            f"HF repo {hf_repo!r} maps to canonical model {repo_canonical!r}, "
            f"which does not match config model_type {model_type!r} "
            f"({spec.canonical_id!r})"
        )
        raise UnsupportedArchitectureError(msg)

    if architectures and not any(arch in spec.architectures for arch in architectures):
        msg = (
            f"Unsupported architectures {list(architectures)!r} for canonical model "
            f"{spec.canonical_id!r}; expected one of {list(spec.architectures)!r}"
        )
        raise UnsupportedArchitectureError(msg)


def resolve_model_identity(
    config: Mapping[str, object],
    *,
    model_ref: str | None = None,
) -> ModelIdentity:
    """Resolve and validate canonical model identity from HF config and repo ref."""
    text_cfg = _validate_text_config(config)
    scopes = (text_cfg, config) if text_cfg is not config else (text_cfg,)
    is_causal = _first_non_none(scopes, "is_causal")
    model_type = str(_first_non_none(scopes, "model_type") or "").strip().lower()
    top_model_type = (
        str(config.get("model_type") or "").strip().lower()
        if text_cfg is not config
        else ""
    )
    architectures = _resolve_architectures(config, text_cfg)
    hf_repo = _normalize_hf_repo_ref(model_ref)
    repo_canonical = (
        HF_REPO_TO_CANONICAL_ID.get(hf_repo.lower()) if hf_repo is not None else None
    )

    if is_causal is False:
        msg = "Non-causal architecture (is_causal=False) is not supported"
        raise UnsupportedArchitectureError(msg)
    if not model_type:
        msg = (
            "HuggingFace config missing required 'model_type'; fails closed. "
            f"Supported models: {_supported_repos_summary()}"
        )
        raise UnsupportedArchitectureError(msg)

    spec = _MODEL_TYPE_TO_SPEC.get(model_type)
    if spec is None:
        msg = (
            f"Unrecognized or unsupported model_type {model_type!r}; fails closed. "
            f"Supported models: {_supported_repos_summary()}"
        )
        raise UnsupportedArchitectureError(msg)
    if top_model_type and top_model_type not in spec.model_types:
        msg = (
            f"Unrecognized or mismatched top-level model_type {top_model_type!r} "
            f"for canonical model {spec.canonical_id!r}; expected one of "
            f"{list(spec.model_types)!r}"
        )
        raise UnsupportedArchitectureError(msg)

    _validate_listed_model_spec(
        spec, model_type, architectures, hf_repo, repo_canonical
    )
    return ModelIdentity(
        canonical_id=spec.canonical_id,
        model_type=model_type,
        architectures=architectures,
        hf_repo=hf_repo,
    )


def _validate_structural_support(
    config: Mapping[str, object],
    *,
    allow_csa2: bool | None = None,
    model_spec: ModelSpec | None = None,
) -> None:
    """Reject unmodeled SSM, LoRA output, primitive, or attention variant configs."""
    text_cfg = _validate_text_config(config)
    has_gdn = _has_gdn_kda_heads(text_cfg)
    if ("ssm_cfg" in text_cfg or "state_size" in text_cfg) and not (
        text_cfg.get("num_attention_heads") or has_gdn
    ):
        msg = "Unmodeled state-space config missing attention and GDN/KDA head keys"
        raise UnsupportedArchitectureError(msg)
    eff_spec = model_spec
    if eff_spec is None:
        scopes = (text_cfg, config) if text_cfg is not config else (text_cfg,)
        model_type = str(_first_non_none(scopes, "model_type") or "").strip().lower()
        eff_spec = _MODEL_TYPE_TO_SPEC.get(model_type)
    eff_allow_csa2 = _allows_csa2(eff_spec) if allow_csa2 is None else allow_csa2
    _validate_false_bool_flags(
        _dedup_mappings(text_cfg, config),
        ("is_encoder_decoder", "encoder_only"),
    )
    _validate_no_reward_heads(text_cfg, config)
    _validate_allowed_primitives(text_cfg, config, eff_spec)
    _validate_modeled_attention_variants(text_cfg, allow_csa2=eff_allow_csa2)
    _validate_layer_types(text_cfg, has_gdn=has_gdn)


def _validate_family_layer_kinds(
    identity: ModelIdentity,
    layer_types: tuple[str, ...],
    kv_lora_rank: int,
    index_topk: int,
) -> None:
    """Reject layer families outside the canonical family structural allowlist."""
    spec = SUPPORTED_MODELS[identity.canonical_id]
    ignored = {"ffn_only", "mlp", "dense_mlp", "moe", "mtp", "ple"}
    canonical_kinds = {
        fam
        for tok in layer_types
        if tok not in ignored
        for fam in _resolve_layer_family(tok, kv_lora_rank, index_topk)
    }
    disallowed = sorted(canonical_kinds - set(spec.allowed_layer_kinds))
    if disallowed:
        msg = (
            f"Canonical model {spec.canonical_id!r} does not allow layer kinds "
            f"{disallowed!r}; expected subset of "
            f"{sorted(spec.allowed_layer_kinds)!r}"
        )
        raise UnsupportedArchitectureError(msg)


def supports(
    config: Mapping[str, object],
    *,
    model_ref: str | None = None,
) -> None:
    """Validate canonical identity and modeled attention/recurrence/FFN families."""
    identity = resolve_model_identity(config, model_ref=model_ref)
    spec = SUPPORTED_MODELS[identity.canonical_id]
    allow_csa2 = _allows_csa2(spec)
    _validate_structural_support(config, allow_csa2=allow_csa2, model_spec=spec)
    text_cfg = _validate_text_config(config)
    raw_layers = text_cfg.get("num_hidden_layers")
    if raw_layers is not None:
        num_layers = _as_int(raw_layers)
        if num_layers > 0:
            kv_lora_rank = _as_int(text_cfg.get("kv_lora_rank"))
            index_topk = _resolve_non_negative_int(text_cfg, "index_topk")
            sliding_window = _as_int(text_cfg.get("sliding_window"))
            specs = (kv_lora_rank, index_topk, sliding_window)
            layer_types = _resolve_layer_types(
                text_cfg, config, num_layers, specs, allow_csa2=allow_csa2
            )
            _validate_family_layer_kinds(
                identity, layer_types, kv_lora_rank, index_topk
            )


def _is_kda_config(text_config: Mapping[str, object]) -> bool:
    """Return True when config declares KDA-style linear attention keys."""
    lin_cfg = _as_mapping(text_config.get("linear_attn_config"))
    if (
        lin_cfg.get("kda_layers") is not None
        or lin_cfg.get("short_conv_kernel_size")
        or lin_cfg.get("kda")
    ):
        return True
    raw_types = _as_sequence(text_config.get("layer_types")) or ()
    return any(str(tok) in ("kda", "kda_attention") for tok in raw_types)


def _parse_dsa_layer_set(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
) -> set[int] | None:
    """Return 0-based DSA layer indices when dsa_layers/indexer_layers is set."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw_dsa = _first_non_none(scopes, "dsa_layers", "indexer_layers")
    if raw_dsa is None:
        return None
    seq = _as_sequence(raw_dsa)
    if seq is None:
        msg = f"Expected sequence for dsa_layers/indexer_layers, got {raw_dsa!r}"
        raise ValueError(msg)
    if seq and all(isinstance(item, bool) for item in seq):
        if len(seq) != num_layers:
            msg = (
                f"Boolean dsa_layers length {len(seq)} "
                f"!= num_hidden_layers {num_layers}"
            )
            raise ValueError(msg)
        return {idx for idx, flag in enumerate(seq) if flag}
    indices: set[int] = set()
    for item in seq:
        idx = item if isinstance(item, int) and not isinstance(item, bool) else None
        if idx is None:
            msg = (
                "dsa_layers/indexer_layers must contain integer indices or a "
                f"boolean mask of length {num_layers}, got {item!r}"
            )
            raise ValueError(msg)
        if idx < 0 or idx >= num_layers:
            msg = f"dsa_layers index {idx} out of range [0, {num_layers})"
            raise ValueError(msg)
        indices.add(idx)
    return indices


def _infer_pattern_layer_types(
    text_config: Mapping[str, object],
    num_layers: int,
    specs: tuple[int, int, int],
    *,
    allow_csa2: bool = False,
) -> tuple[str, ...]:
    """Infer layer types from interval, attention list, or override pattern."""
    kv_lora_rank, index_topk, sliding_window = specs
    lin_cfg = _as_mapping(text_config.get("linear_attn_config"))
    kda_layers = _as_sequence(lin_cfg.get("kda_layers"))
    if kda_layers is not None:
        kda_set = {_as_int(x) for x in kda_layers}
        att_tok = (
            "dsa"
            if (kv_lora_rank > 0 and index_topk > 0)
            else ("mla" if kv_lora_rank > 0 else "full_attention")
        )
        return tuple(
            "kda" if (i + 1) in kda_set else att_tok for i in range(num_layers)
        )
    raw_interval = text_config.get("full_attention_interval")
    interval = _as_int(raw_interval, 0)
    if raw_interval is not None and interval <= 0:
        msg = f"full_attention_interval must be positive, got {raw_interval!r}"
        raise ValueError(msg)
    if interval > 0:
        att_tok = (
            "dsa"
            if (kv_lora_rank > 0 and index_topk > 0)
            else ("mla" if kv_lora_rank > 0 else "full_attention")
        )
        lin_tok = "kda" if _is_kda_config(text_config) else "linear_attention"
        return tuple(
            att_tok if (i + 1) % interval == 0 else lin_tok for i in range(num_layers)
        )
    attn_list = _as_sequence(text_config.get("attn_type_list"))
    if attn_list is not None and len(attn_list) == num_layers:
        return tuple(
            "full_attention" if _as_int(v, 0) == 1 else "linear_attention"
            for v in attn_list
        )
    hybrid_pattern = text_config.get("hybrid_override_pattern")
    if isinstance(hybrid_pattern, str) and len(hybrid_pattern.strip()) == num_layers:
        pattern_text = hybrid_pattern.strip()
        if any(ch not in HYBRID_PATTERN_MAP for ch in pattern_text):
            msg = f"Unsupported hybrid_override_pattern tokens in {pattern_text!r}"
            raise UnsupportedArchitectureError(msg)
        return tuple(HYBRID_PATTERN_MAP[ch] for ch in pattern_text)
    sw_pat = _as_int(
        text_config.get("sliding_window_pattern")
        or text_config.get("_sliding_window_pattern"),
        0,
    )
    use_sw = text_config.get("use_sliding_window")
    eff_sliding_window = 0 if use_sw is False else sliding_window
    if allow_csa2 and _is_csa2_config(text_config):
        default_layers = ("csa2",) * num_layers
    elif eff_sliding_window > 0:
        if sw_pat < 1:
            msg = (
                "Config specifies sliding_window without explicit layer_types "
                "or sliding_window_pattern"
            )
            raise ValueError(msg)
        default_layers = tuple(
            "full_attention" if (i + 1) % sw_pat == 0 else "sliding_attention"
            for i in range(num_layers)
        )
    elif kv_lora_rank > 0:
        default_mla = "dsa" if index_topk > 0 else "mla"
        default_layers = (default_mla,) * num_layers
    else:
        sparse_cfg = _require_optional_mapping(
            text_config.get("sparse_attention_config"), "sparse_attention_config"
        )
        raw_use_sparse = sparse_cfg.get("use_sparse_attention")
        use_sparse = (
            _parse_strict_bool(raw_use_sparse, "use_sparse_attention")
            if raw_use_sparse is not None
            else False
        )
        if use_sparse:
            sparse_mask = _resolve_msa_sparse_mask(sparse_cfg, num_layers)
            default_layers = tuple(
                "sparse_gqa" if enabled else "full_attention" for enabled in sparse_mask
            )
        else:
            default_layers = ("full_attention",) * num_layers
    return default_layers


_MLA_OR_FULL_ATTN_TOKENS: frozenset[str] = frozenset(
    {tok for tok, fam in LAYER_TYPE_MAP.items() if fam in ("mla", "dsa")}
    | {"full_attention", "attention"}
)


def _validate_full_attention_interval(
    raw_interval: object,
    layer_types: tuple[str, ...],
) -> None:
    """Cross-check full_attention_interval against explicit layer_types."""
    if raw_interval is None:
        return
    interval = _as_int(raw_interval, 0)
    if interval <= 0:
        msg = f"full_attention_interval must be positive, got {raw_interval!r}"
        raise ValueError(msg)
    full_tokens = _MLA_OR_FULL_ATTN_TOKENS | {"indexed_attention"}
    mismatches = [
        idx
        for idx, tok in enumerate(layer_types)
        if ((idx + 1) % interval == 0) != (tok in full_tokens)
    ]
    if mismatches:
        msg = (
            f"full_attention_interval={interval} conflicts with explicit "
            f"layer_types at indices {mismatches[:5]}"
        )
        raise ValueError(msg)


def _resolve_layer_types(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
    specs: tuple[int, int, int],
    *,
    allow_csa2: bool = False,
) -> tuple[str, ...]:
    """Resolve sequence of layer type strings for each transformer layer."""
    kv_lora_rank, _, _ = specs
    dsa_set = _parse_dsa_layer_set(text_config, config, num_layers)
    raw_interval = text_config.get("full_attention_interval")
    raw_types = _as_sequence(text_config.get("layer_types"))
    if raw_types is not None:
        if len(raw_types) != num_layers:
            msg = (
                f"layer_types length {len(raw_types)} != num_hidden_layers {num_layers}"
            )
            raise ValueError(msg)
        layer_types = tuple(str(x) for x in raw_types)
        for token in layer_types:
            if token not in VALID_LAYER_TOKENS:
                supported = sorted(VALID_LAYER_TOKENS)
                msg = f"Unknown layer_type {token!r}; supported tokens: {supported}"
                raise ValueError(msg)
        _validate_full_attention_interval(raw_interval, layer_types)
    else:
        layer_types = _infer_pattern_layer_types(
            text_config, num_layers, specs, allow_csa2=allow_csa2
        )
    if dsa_set is not None and kv_lora_rank > 0:
        return tuple(
            ("dsa" if idx in dsa_set else "mla")
            if layer_tok in _MLA_OR_FULL_ATTN_TOKENS
            else layer_tok
            for idx, layer_tok in enumerate(layer_types)
        )
    return layer_types


# Config keys that name the routed experts per token, in lookup order. A sampling
# `top_k` in the same config is not one of them.
_ROUTED_EXPERTS_PER_TOKEN_KEYS: tuple[str, ...] = (
    "num_experts_per_tok",
    "num_experts_per_token",
    "experts_per_token",
    "num_selected_experts",
)


def config_has_routed_experts(
    config: Mapping[str, object] | None,
    *,
    is_draft: bool = False,
) -> bool:
    """Return whether an HF config declares routed experts.

    Args:
        config: HuggingFace config dict, or None when no config is loaded.
        is_draft: True when ``config`` is a companion draft config, enabling
            ``dspark_n_routed_experts`` inspection without altering dense target
            configs that only carry inline DSpark keys.

    Returns:
        True when the text config (or the top-level config when there is no
        text config) activates routed experts in at least one layer, and True
        with no config so callers keep both dense and expert roles by default.
    """
    if config is None:
        return True
    text_config = config.get("text_config")
    scope = text_config if isinstance(text_config, Mapping) else config
    num_experts, _, _, _, _ = _resolve_moe_dimensions(scope)
    if num_experts <= 0:
        draft_archs = _resolve_architectures(config, scope)
        has_dspark = any(
            "dspark" in arch.lower() or "dflash" in arch.lower() for arch in draft_archs
        ) or ("dspark_config" in config or "dspark_config" in scope)
        if not (is_draft or has_dspark):
            return False
        dspark_cfg = (
            _require_optional_mapping(
                _first_non_none((scope, config), "dspark_config"), "dspark_config"
            )
            or None
        )
        all_scopes = tuple(s for s in (scope, config, dspark_cfg) if s is not None)
        raw_use_dense = _first_non_none(
            all_scopes, "dspark_use_dense_ffn", "use_dense_ffn"
        )
        use_dense = (
            _parse_strict_bool(raw_use_dense, "dspark_use_dense_ffn")
            if raw_use_dense is not None
            else False
        )
        draft_experts, _ = _resolve_draft_moe_params(
            all_scopes, use_dense=use_dense, dspark_config=dspark_cfg
        )
        return draft_experts > 0
    scopes = (scope, config) if scope is not config else (scope,)
    raw_mlp_layer_types = _as_sequence(_first_non_none(scopes, "mlp_layer_types"))
    moe_freq_seq = _as_sequence(_first_non_none(scopes, "moe_layer_freq"))
    if raw_mlp_layer_types is None and moe_freq_seq is None:
        return True
    raw_layers = _first_non_none(scopes, "num_hidden_layers", "num_layers")
    num_layers = (
        _require_int_field(raw_layers, "num_hidden_layers", min_value=0)
        if raw_layers is not None
        else None
    )
    if raw_mlp_layer_types is not None:
        eff_layers = len(raw_mlp_layer_types) if num_layers is None else num_layers
        return "moe" in _parse_mlp_layer_types(raw_mlp_layer_types, eff_layers)
    return moe_freq_seq is None or "moe" in _parse_moe_layer_freq_mask(
        moe_freq_seq, len(moe_freq_seq) if num_layers is None else num_layers
    )


def _resolve_dense_and_moe_inter(
    text_config: Mapping[str, object],
    num_experts: int,
) -> tuple[int, int]:
    """Resolve (dense_inter, moe_inter), supporting separate dense and routed keys."""
    raw_dense = _as_int(text_config.get("dense_intermediate_size"))
    raw_inter = _as_int(text_config.get("intermediate_size"))
    raw_moe_val = _first_present(text_config, "moe_intermediate_size", "latent_moe_dim")
    if (
        raw_dense > 0
        and raw_inter > 0
        and raw_dense != raw_inter
        and (num_experts <= 0 or raw_moe_val is not None)
    ):
        msg = (
            "Conflicting HF config alias keys: "
            f"dense_intermediate_size={raw_dense} vs intermediate_size={raw_inter}"
        )
        raise ValueError(msg)
    dense_inter = raw_dense if raw_dense > 0 else raw_inter
    moe_inter = _as_int(raw_moe_val)
    if num_experts > 0 and moe_inter == 0:
        moe_inter = raw_inter if raw_inter > 0 else raw_dense
    return dense_inter, moe_inter


def _resolve_moe_dimensions(
    text_config: Mapping[str, object],
) -> tuple[int, int, int, int, int]:
    """Resolve (num_experts, top_k, dense_inter, moe_inter, shared_inter)."""
    num_experts = _as_int(
        _first_present(
            text_config, "num_experts", "n_routed_experts", "num_local_experts"
        )
    )
    dense_inter, moe_inter = _resolve_dense_and_moe_inter(text_config, num_experts)

    num_shared = _as_int(
        _first_present(text_config, "n_shared_experts", "num_shared_experts")
    )
    shared_inter = _as_int(
        _first_present(
            text_config,
            "shared_expert_intermediate_size",
            "shared_intermediate_size",
        )
    )
    if shared_inter == 0 and num_shared > 0 and moe_inter > 0:
        shared_inter = num_shared * moe_inter

    top_k = _as_int(_first_present(text_config, *_ROUTED_EXPERTS_PER_TOKEN_KEYS))
    if num_experts > 0 and top_k <= 0:
        accepted_keys = ", ".join(_ROUTED_EXPERTS_PER_TOKEN_KEYS)
        msg = f"MoE config names no routed experts per token ({accepted_keys})"
        raise ValueError(msg)
    return num_experts, top_k, dense_inter, moe_inter, shared_inter


def _parse_moe_layer_freq_mask(
    raw_freq: Sequence[object],
    num_layers: int,
) -> tuple[str, ...]:
    """Validate and convert a per-layer 0/1 moe_layer_freq list to FFN kinds."""
    return tuple(
        "moe" if enabled else "dense"
        for enabled in _parse_binary_layer_mask(raw_freq, num_layers, "moe_layer_freq")
    )


def _parse_mlp_layer_types(
    raw_mlp_layer_types: Sequence[object],
    num_layers: int,
) -> tuple[str, ...]:
    """Validate and normalize ``mlp_layer_types`` tokens to 'dense' or 'moe'."""
    if len(raw_mlp_layer_types) != num_layers:
        msg = (
            f"mlp_layer_types length {len(raw_mlp_layer_types)} "
            f"!= num_hidden_layers {num_layers}"
        )
        raise ValueError(msg)
    resolved: list[str] = []
    for item in raw_mlp_layer_types:
        token = str(item).strip().lower()
        mapped = _MLP_LAYER_TYPE_MAP.get(token)
        if mapped is None:
            msg = f"Unknown mlp_layer_types token {token!r}"
            raise ValueError(msg)
        resolved.append(mapped)
    return tuple(resolved)


def _resolve_ffn_kinds(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
    num_experts: int,
) -> tuple[str, ...]:
    """Resolve (moe, dense, none) kind for each layer's feed-forward network."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    # Read structural FFN metadata upfront so KeyTracker records explicit handling.
    raw_mlp_layer_types = _as_sequence(_first_non_none(scopes, "mlp_layer_types"))
    raw_mlp_only_layers = _as_sequence(_first_non_none(scopes, "mlp_only_layers"))
    raw_moe_layer_freq = _first_non_none(scopes, "moe_layer_freq")
    moe_freq_seq = _as_sequence(raw_moe_layer_freq)
    moe_layer_freq = 0 if moe_freq_seq is not None else _as_int(raw_moe_layer_freq or 0)
    first_k_dense = _as_int(_first_non_none(scopes, "first_k_dense_replace") or 0)
    hybrid_override = str(text_config.get("hybrid_override_pattern") or "").strip()
    raw_moe_layers = _as_sequence(text_config.get("moe_layers"))
    interleave_step = _as_int(text_config.get("interleave_moe_layer_step"), 0)

    if raw_mlp_layer_types is not None:
        return _parse_mlp_layer_types(raw_mlp_layer_types, num_layers)
    if hybrid_override and len(hybrid_override) == num_layers:
        return tuple(
            "moe" if ch == "E" else ("dense" if ch == "-" else "none")
            for ch in hybrid_override
        )
    if raw_moe_layers is not None:
        moe_set = {_as_int(x) for x in raw_moe_layers}
        return tuple("moe" if i in moe_set else "dense" for i in range(num_layers))
    if num_experts <= 0:
        return ("dense",) * num_layers
    if moe_freq_seq is not None:
        return _parse_moe_layer_freq_mask(moe_freq_seq, num_layers)
    if raw_mlp_only_layers:
        dense_set = {_as_int(x) for x in raw_mlp_only_layers}
        return tuple(
            "dense" if (i in dense_set or i < first_k_dense) else "moe"
            for i in range(num_layers)
        )
    if interleave_step > 1:
        return tuple(
            "moe" if (i + 1) % interleave_step == 0 else "dense"
            for i in range(num_layers)
        )
    if moe_layer_freq > 1:
        return tuple(
            "moe" if (i >= first_k_dense and i % moe_layer_freq == 0) else "dense"
            for i in range(num_layers)
        )
    return tuple("dense" if i < first_k_dense else "moe" for i in range(num_layers))


def _resolve_linear_attention_dimensions(
    text_config: Mapping[str, object],
    layer_types: tuple[str, ...],
    attn_dims: tuple[int, int, int],
) -> tuple[int, int, int, int, int]:
    """Resolve (lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel)."""
    num_heads, num_kv_heads, head_dim = attn_dims
    lin_cfg = _as_mapping(text_config.get("linear_attn_config"))
    has_attn_list = text_config.get("attn_type_list") is not None
    lin_k_heads = _as_int(
        text_config.get("linear_num_key_heads")
        or lin_cfg.get("num_key_heads")
        or lin_cfg.get("num_heads")
        or text_config.get("mamba_num_heads")
        or (num_kv_heads if has_attn_list else 0)
    )
    lin_v_heads = _as_int(
        text_config.get("linear_num_value_heads")
        or lin_cfg.get("num_value_heads")
        or lin_cfg.get("num_heads")
        or text_config.get("mamba_num_heads")
        or (num_heads if has_attn_list else 0)
    )
    lin_k_dim = _as_int(
        text_config.get("linear_key_head_dim")
        or lin_cfg.get("key_head_dim")
        or lin_cfg.get("head_dim")
        or text_config.get("mamba_head_dim")
        or (head_dim if has_attn_list else 0)
    )
    lin_v_dim = _as_int(
        text_config.get("linear_value_head_dim")
        or lin_cfg.get("value_head_dim")
        or lin_cfg.get("head_dim")
        or text_config.get("mamba_head_dim")
        or (head_dim if has_attn_list else 0)
    )

    has_linear = any(t in LINEAR_ATTENTION_LAYER_TOKENS for t in layer_types)
    raw_conv = (
        text_config.get("linear_conv_kernel_dim")
        or lin_cfg.get("short_conv_kernel_size")
        or lin_cfg.get("conv_kernel_size")
        or lin_cfg.get("linear_conv_kernel_dim")
        or text_config.get("conv_kernel")
        or text_config.get("d_conv")
    )
    if has_linear:
        if raw_conv is None:
            if has_attn_list:
                return lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, 0
            msg = (
                "Model with linear-attention layers missing required field: "
                "'linear_conv_kernel_dim'"
            )
            raise ValueError(msg)
        conv_kernel = _as_int(raw_conv)
    else:
        conv_kernel = 0
    return lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel


def _resolve_mtp_layers(
    text_config: Mapping[str, object], config: Mapping[str, object]
) -> int:
    """Resolve number of Multi-Token Prediction (MTP) layers."""
    mtp_raw = text_config.get("mtp_num_hidden_layers")
    if mtp_raw is None:
        mtp_raw = config.get("mtp_num_hidden_layers")
    if mtp_raw is None:
        mtp_raw = text_config.get(
            "num_nextn_predict_layers", config.get("num_nextn_predict_layers", 0)
        )
    return _as_int(mtp_raw)


def _resolve_compress_ratios(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
    mtp_layers: int = 0,
    *,
    allow_zero: bool = False,
) -> tuple[float, ...]:
    """Resolve per-layer KV compression or retention ratios."""
    raw_compress_ratios = _as_sequence(
        text_config.get("compress_ratios", config.get("compress_ratios"))
    )
    if raw_compress_ratios is None or not raw_compress_ratios:
        return ()
    total_len = len(raw_compress_ratios)
    if total_len != num_layers and not (
        mtp_layers > 0 and total_len == num_layers + mtp_layers
    ):
        msg = f"compress_ratios length {total_len} != num_hidden_layers {num_layers}"
        raise ValueError(msg)
    all_ratios = tuple(_as_float(item) for item in raw_compress_ratios)
    if any(not math.isfinite(ratio) for ratio in all_ratios):
        msg = f"compress_ratios entries must be finite, got {all_ratios}"
        raise ValueError(msg)
    if allow_zero:
        if any(ratio < 0.0 for ratio in all_ratios):
            msg = f"compress_ratios entries must be >= 0, got {all_ratios}"
            raise ValueError(msg)
    elif any(ratio <= 0.0 for ratio in all_ratios):
        msg = f"compress_ratios entries must be > 0, got {all_ratios}"
        raise ValueError(msg)
    return all_ratios[:num_layers]


def _resolve_block_parallel(
    text_config: Mapping[str, object], config: Mapping[str, object]
) -> int:
    """Resolve block parallelism factor (1 or 2)."""
    raw_block_parallel = text_config.get("block_parallel", config.get("block_parallel"))
    if raw_block_parallel is None:
        raw_block_parallel = text_config.get(
            "parallel_attn_mlp", config.get("parallel_attn_mlp", 1)
        )
    if isinstance(raw_block_parallel, bool):
        return BLOCK_PARALLEL_ENABLED if raw_block_parallel else 1
    return max(1, _as_int(raw_block_parallel, 1))


def _resolve_ffn_num_matrices(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
) -> int:
    """Resolve per-layer FFN matrix multiplier (2 non-gated, 3 gated)."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw_num_matrices = _first_non_none(scopes, "ffn_num_matrices")
    if raw_num_matrices is not None:
        num_matrices = _as_int(raw_num_matrices)
        if num_matrices not in (NON_GATED_MATMUL_COUNT, GLU_MATMUL_COUNT):
            msg = f"Unsupported ffn_num_matrices={num_matrices!r}; expected 2 or 3"
            raise ValueError(msg)
        return num_matrices
    raw_gated = _first_non_none(scopes, "is_gated_mlp")
    if raw_gated is not None:
        return GLU_MATMUL_COUNT if bool(raw_gated) else NON_GATED_MATMUL_COUNT
    return GLU_MATMUL_COUNT


def _resolve_indexer_types(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
) -> tuple[str, ...]:
    """Resolve optional per-layer IndexShare indexer_types ('full' or 'shared')."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    raw = _as_sequence(_first_non_none(scopes, "indexer_types"))
    if raw is None:
        return ()
    if len(raw) != num_layers:
        msg = f"indexer_types length {len(raw)} != num_hidden_layers {num_layers}"
        raise ValueError(msg)
    tokens = tuple(str(item).strip().lower() for item in raw)
    invalid_tokens = [token for token in tokens if token not in _VALID_INDEXER_TYPES]
    if invalid_tokens:
        msg = (
            f"Unknown indexer_types tokens {invalid_tokens!r}; "
            "expected 'full' or 'shared'"
        )
        raise ValueError(msg)
    return tokens


@dataclass(frozen=True, slots=True)
class _ExtendedGeometryFields:
    """Auxiliary architecture dimensions parsed alongside core attention/FFN sizes."""

    mtp_layers: int
    ple_layer_ids: tuple[int, ...]
    ple_dim: int
    indexer_types: tuple[str, ...]
    index_share_for_mtp_iteration: bool
    qsa_budget: int
    hc_lowrank: int
    first_k: int
    compress_ratios: tuple[float, ...]
    block_parallel: int
    mtp_inter: int
    hc_mult: int
    tie_word_embeddings: bool
    vocab: int
    weight_block_size: tuple[int, int]
    max_position_embeddings: int


def _extract_extended_fields(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
    num_layers: int,
    *,
    allow_csa2: bool = False,
) -> _ExtendedGeometryFields:
    """Parse MTP, PLE, IndexShare, HC, vocab, and block-quant dimensions."""
    scopes = (text_config, config) if text_config is not config else (text_config,)
    mtp_layers = _resolve_mtp_layers(text_config, config)
    ple_layer_ids = _resolve_ple_layer_ids(text_config, config, num_layers)
    dedicated_mtp_emb = _first_non_none(scopes, "mtp_use_dedicated_embeddings")
    if dedicated_mtp_emb is True and mtp_layers > 0:
        msg = (
            "Dedicated MTP embeddings (mtp_use_dedicated_embeddings=True) "
            "are not modeled yet"
        )
        raise UnsupportedArchitectureError(msg)
    raw_hc = (
        _first_non_none(
            scopes,
            "mhc_num_streams",
            "hc_mult",
            "hc_count",
            "hyper_connection_mult",
        )
        or 1
    )
    qcfg = _as_mapping(_first_non_none(scopes, "quantization_config"))
    raw_wbs = _as_sequence(qcfg.get("weight_block_size"))
    weight_block_size = (
        (
            max(1, _as_int(raw_wbs[0], 1)),
            max(1, _as_int(raw_wbs[1], 1)),
        )
        if raw_wbs is not None and len(raw_wbs) == WEIGHT_BLOCK_DIM_LEN
        else (1, 1)
    )
    raw_qsa_budget = _first_non_none(scopes, "indexer_budget")
    qsa_budget = (
        _require_int_field(raw_qsa_budget, "indexer_budget", min_value=0)
        if raw_qsa_budget is not None
        else 0
    )
    return _ExtendedGeometryFields(
        mtp_layers=mtp_layers,
        ple_layer_ids=ple_layer_ids,
        ple_dim=_resolve_ple_dim(scopes),
        indexer_types=_resolve_indexer_types(text_config, config, num_layers),
        index_share_for_mtp_iteration=bool(
            _first_non_none(scopes, "index_share_for_mtp_iteration") or False
        ),
        qsa_budget=qsa_budget,
        hc_lowrank=_as_int(_first_non_none(scopes, "hc_lowrank") or 0),
        first_k=_as_int(_first_non_none(scopes, "first_k_dense_replace") or 0),
        compress_ratios=_resolve_compress_ratios(
            text_config,
            config,
            num_layers,
            mtp_layers,
            allow_zero=allow_csa2 and _is_csa2_config(text_config),
        ),
        block_parallel=_resolve_block_parallel(text_config, config),
        mtp_inter=_as_int(_first_non_none(scopes, "mtp_intermediate_size") or 0),
        hc_mult=max(1, _as_int(raw_hc, 1)),
        tie_word_embeddings=bool(
            _first_non_none(scopes, "tie_word_embeddings") or False
        ),
        vocab=_as_int(_first_non_none(scopes, "vocab_size") or 0),
        weight_block_size=weight_block_size,
        max_position_embeddings=_as_int(
            _first_non_none(scopes, "max_position_embeddings") or 0
        ),
    )


def _require_strict_positive_int(mapping: Mapping[str, object], key: str) -> int:
    """Validate and return a strict positive integer field from HF config mapping."""
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        msg = f"{key} must be a positive integer, got {val!r}"
        raise ValueError(msg)
    return val


def _validate_present_geometry_fields(
    text_config: Mapping[str, object],
    config: Mapping[str, object],
) -> tuple[int, int, int]:
    """Validate required and present-optional core structural fields after identity."""
    hidden = _require_strict_positive_int(text_config, "hidden_size")
    num_layers = _require_strict_positive_int(text_config, "num_hidden_layers")
    num_heads = _require_strict_positive_int(text_config, "num_attention_heads")
    if "vocab_size" in text_config:
        _require_strict_positive_int(text_config, "vocab_size")
    elif "vocab_size" in config:
        _require_strict_positive_int(config, "vocab_size")
    raw_layer_types = text_config.get("layer_types")
    if raw_layer_types is not None and (
        isinstance(raw_layer_types, (str, bytes))
        or not isinstance(raw_layer_types, Sequence)
    ):
        msg = f"layer_types must be a sequence of strings, got {raw_layer_types!r}"
        raise ValueError(msg)
    return hidden, num_layers, num_heads


def _merge_msa_index_dims(
    index_n_heads: int,
    index_head_dim: int,
    sparse_idx_heads: int,
    sparse_idx_dim: int,
) -> tuple[int, int]:
    """Merge top-level and MSA indexer dims, failing on explicit conflicts."""
    if sparse_idx_heads > 0 and index_n_heads > 0 and sparse_idx_heads != index_n_heads:
        msg = (
            f"Conflicting index head counts: index_n_heads={index_n_heads} "
            f"vs sparse_num_index_heads={sparse_idx_heads}"
        )
        raise ValueError(msg)
    if sparse_idx_dim > 0 and index_head_dim > 0 and sparse_idx_dim != index_head_dim:
        msg = (
            f"Conflicting index head dims: index_head_dim={index_head_dim} "
            f"vs sparse_index_dim={sparse_idx_dim}"
        )
        raise ValueError(msg)
    return (
        index_n_heads if index_n_heads > 0 else sparse_idx_heads,
        index_head_dim if index_head_dim > 0 else sparse_idx_dim,
    )


def _select_single_sparse_attn(
    candidates: tuple[SparseAttnSpec | None, ...],
    *,
    qsa_budget: int,
) -> SparseAttnSpec | None:
    """Return the sole active SparseAttnSpec, rejecting multiple sparse primitives."""
    active = [spec for spec in candidates if spec is not None]
    active_kinds = [spec.kind for spec in active]
    if qsa_budget > 0 and "qsa" not in active_kinds and active:
        active_kinds.append("qsa")
    if len(active_kinds) > 1:
        kinds = ", ".join(active_kinds)
        msg = f"Config enables multiple sparse attention primitives: {kinds}"
        raise ValueError(msg)
    return active[0] if active else None


def _extract_geometry_for_identity(
    config: Mapping[str, object],
    identity: ModelIdentity,
    *,
    draft_config: Mapping[str, object] | None = None,
) -> ModelGeometry:
    """Extract ModelGeometry from cfg after identity and structural checks."""
    subconfig = _as_mapping(config.get("text_config"))
    text_config: Mapping[str, object] = subconfig if subconfig else config
    hidden, num_layers, num_heads = _validate_present_geometry_fields(
        text_config, config
    )
    allow_csa2 = _allows_csa2(SUPPORTED_MODELS.get(identity.canonical_id))
    _validate_modeled_attention_variants(text_config, allow_csa2=allow_csa2)
    raw_kv_heads = text_config.get("num_key_value_heads")
    num_kv_heads = num_heads if raw_kv_heads is None else _as_int(raw_kv_heads)
    raw_head_dim = _as_int(text_config.get("head_dim"))
    head_dim = hidden // num_heads if raw_head_dim <= 0 else raw_head_dim

    kv_lora_rank = _as_int(text_config.get("kv_lora_rank"))
    q_lora_rank = _as_int(text_config.get("q_lora_rank"))
    qk_nope_head_dim = _as_int(text_config.get("qk_nope_head_dim"))
    qk_rope_head_dim = _as_int(text_config.get("qk_rope_head_dim"))
    v_head_dim = _as_int(text_config.get("v_head_dim"))
    index_n_heads = _as_int(
        _first_present(text_config, "index_n_heads", "indexer_n_heads")
    )
    index_head_dim = _as_int(
        _first_present(text_config, "index_head_dim", "indexer_head_dim")
    )
    index_topk = _resolve_non_negative_int(text_config, "index_topk")
    sliding_window = _as_int(text_config.get("sliding_window"))
    global_head_dim = _as_int(text_config.get("global_head_dim"))

    layer_types = _resolve_layer_types(
        text_config,
        config,
        num_layers,
        (kv_lora_rank, index_topk, sliding_window),
        allow_csa2=allow_csa2,
    )
    msa_sparse, sparse_idx_heads, sparse_idx_dim = _resolve_msa_sparse_attn(
        text_config, num_layers
    )
    index_n_heads, index_head_dim = _merge_msa_index_dims(
        index_n_heads, index_head_dim, sparse_idx_heads, sparse_idx_dim
    )
    num_experts, top_k, dense_inter, moe_inter, shared_inter = _resolve_moe_dimensions(
        text_config
    )
    ffn_kinds = _resolve_ffn_kinds(text_config, config, num_layers, num_experts)
    ffn_num_matrices = _resolve_ffn_num_matrices(text_config, config)
    lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel = (
        _resolve_linear_attention_dimensions(
            text_config, layer_types, (num_heads, num_kv_heads, head_dim)
        )
    )
    extended = _extract_extended_fields(
        text_config, config, num_layers, allow_csa2=allow_csa2
    )
    scopes = (text_config, config) if text_config is not config else (text_config,)
    sparse_attn = _select_single_sparse_attn(
        (
            _resolve_csa2_sparse_spec(
                text_config,
                num_layers,
                head_dim,
                sliding_window,
                index_topk=index_topk,
            ),
            msa_sparse,
            _resolve_qsa_sparse_spec(
                scopes,
                layer_types,
                (
                    kv_lora_rank,
                    head_dim,
                    index_head_dim,
                    num_kv_heads,
                    extended.qsa_budget,
                ),
            ),
        ),
        qsa_budget=extended.qsa_budget,
    )
    if sparse_attn is not None and sparse_attn.kind == "qsa" and index_head_dim <= 0:
        index_head_dim = head_dim
    host_tables = _resolve_engram_host_tables(
        text_config, num_layers, hidden, extended.hc_mult
    ) + _resolve_ple_host_tables(
        scopes, extended.ple_layer_ids, (hidden, extended.hc_mult, extended.ple_dim)
    )
    draft = _resolve_draft_spec(
        draft_config,
        main_num_layers=num_layers,
        main_hidden=hidden,
        target_scopes=scopes,
    )
    if draft is None:
        draft = _resolve_inline_dspark_spec(
            text_config,
            layer_types,
            (
                extended.mtp_layers,
                moe_inter,
                shared_inter,
                dense_inter,
                sliding_window,
            ),
        )
    if draft is None:
        draft = _resolve_mtp_draft_spec(
            scopes,
            extended.mtp_layers,
            sparse_attn,
            (num_experts, top_k, moe_inter, shared_inter, dense_inter),
        )

    return ModelGeometry(
        hidden=hidden,
        num_layers=num_layers,
        layer_types=layer_types,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        attn_output_gate=_resolve_attn_output_gate(text_config, config),
        linear_k_heads=lin_k_heads,
        linear_v_heads=lin_v_heads,
        linear_k_dim=lin_k_dim,
        linear_v_dim=lin_v_dim,
        conv_kernel=conv_kernel,
        num_experts=num_experts,
        top_k=top_k,
        moe_inter=moe_inter,
        shared_inter=shared_inter,
        vocab=extended.vocab,
        mtp_layers=(
            draft.num_layers
            if (extended.mtp_layers == 0 and draft is not None and draft.kind == "mtp")
            else extended.mtp_layers
        ),
        dense_inter=dense_inter,
        hc_mult=extended.hc_mult,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        sliding_window=sliding_window,
        first_k_dense_replace=extended.first_k,
        ple_dim=extended.ple_dim,
        compress_ratios=extended.compress_ratios,
        block_parallel=extended.block_parallel,
        mtp_inter=extended.mtp_inter,
        n_moe_layers=ffn_kinds.count("moe"),
        n_dense_layers=ffn_kinds.count("dense"),
        global_head_dim=global_head_dim,
        ffn_kinds=ffn_kinds,
        weight_block_size=extended.weight_block_size,
        routed_expert_hidden=_as_int(text_config.get("routed_expert_hidden_size", 0)),
        ffn_num_matrices=ffn_num_matrices,
        tie_word_embeddings=extended.tie_word_embeddings,
        model_id=identity.canonical_id,
        indexer_types=extended.indexer_types,
        index_share_for_mtp_iteration=extended.index_share_for_mtp_iteration,
        qsa_budget=extended.qsa_budget,
        hc_lowrank=extended.hc_lowrank,
        ple_layer_ids=extended.ple_layer_ids,
        max_position_embeddings=extended.max_position_embeddings,
        sparse_attn=sparse_attn,
        host_tables=host_tables,
        draft=draft,
    )


def _from_hf_config_dry_run(
    config: Mapping[str, object],
    *,
    draft_config: Mapping[str, object] | None = None,
) -> ModelGeometry:
    """Private dry-run extractor for audit_hf_config on blocked unlisted configs."""
    text_cfg = _validate_text_config(config)
    scopes = (text_cfg, config) if text_cfg is not config else (text_cfg,)
    model_type = str(_first_non_none(scopes, "model_type") or "").strip().lower()
    spec = _MODEL_TYPE_TO_SPEC.get(model_type)
    allow_csa2 = _allows_csa2(spec)
    _validate_structural_support(config, allow_csa2=allow_csa2, model_spec=spec)
    identity = ModelIdentity(
        canonical_id=spec.canonical_id
        if spec is not None
        else (model_type or "unlisted"),
        model_type=model_type,
        architectures=_resolve_architectures(config, text_cfg),
        hf_repo=None,
    )
    return _extract_geometry_for_identity(config, identity, draft_config=draft_config)


def from_hf_config(
    config: Mapping[str, object],
    *,
    model_ref: str | None = None,
    draft_config: Mapping[str, object] | None = None,
) -> ModelGeometry:
    """Build ModelGeometry from a supported HuggingFace config mapping."""
    identity = resolve_model_identity(config, model_ref=model_ref)
    spec = SUPPORTED_MODELS[identity.canonical_id]
    allow_csa2 = _allows_csa2(spec)
    _validate_structural_support(config, allow_csa2=allow_csa2, model_spec=spec)
    geometry = _extract_geometry_for_identity(
        config, identity, draft_config=draft_config
    )
    _validate_family_layer_kinds(
        identity, geometry.layer_types, geometry.kv_lora_rank, geometry.index_topk
    )
    return geometry
