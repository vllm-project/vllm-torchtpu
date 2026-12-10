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
# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/config.py at
# 54a9ec7bb08f1f9673dba6ba4fa06a480a87e232.
#   Owned by models/qwen4_exp from this copy on.
"""Single admission boundary for the FP8, text-only TPU S1 implementation."""

import dataclasses
import math
from collections import defaultdict
from types import SimpleNamespace

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.config import (
    Qwen4ExpForCausalLMConfig,
    VerifyAndUpdateConfig,
)
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_torchtpu.gdn_pool_layout import unified_kv_layout_enabled_for_architecture
from vllm_torchtpu.worker import cpu_pinning, kv_budget_pin

from . import envs, plan
from .ple_host import host_available_memory

logger = init_logger(__name__)

PD_CONNECTOR = "Qwen4ExpRaidenConnector"
PD_CONNECTOR_MODULE = "vllm_torchtpu.models.qwen4_exp.experimental.pd_connector"
OFFLOAD_CONNECTOR = "TPURaidenOffloadingConnector"
OFFLOAD_CONNECTOR_MODULE = "vllm_torchtpu.offload.raiden_connector"
MULTI_CONNECTOR = "TPUMultiConnector"
MULTI_CONNECTOR_MODULE = "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector"

_NON_PREFIX_CACHEABLE: dict[type, type] = {}


def _non_prefix_cacheable_type(cls: type) -> type:
    name = f"NonPrefixCacheable{cls.__name__}"
    sub = type(
        name,
        (cls,),
        {
            "prefix_cacheable": property(lambda self: False),
            # Never share a bucket with the target's specs
            # (kv_group_size.kv_cache_layer_buckets / ensure_kv_group_size_rule).
            "kv_cache_bucket": "q38-f2-producer-draft",
            "__module__": __name__,
            "__qualname__": name,
        },
    )
    globals()[name] = sub
    _NON_PREFIX_CACHEABLE[cls] = sub
    return sub


_DRAFT_BUCKET = "q38-f2-producer-draft"
_DRAFT_CACHEABLE: dict[type, type] = {}


def _draft_cacheable_type(cls: type) -> type:
    name = f"DraftCacheable{cls.__name__}"
    sub = type(
        name,
        (cls,),
        {
            # prefix_cacheable is inherited (True); only the bucket differs.
            "kv_cache_bucket": _DRAFT_BUCKET,
            "q38_kv_bucket": _DRAFT_BUCKET,
            "__module__": __name__,
            "__qualname__": name,
        },
    )
    globals()[name] = sub
    _DRAFT_CACHEABLE[cls] = sub
    return sub


def draft_cacheable_bucketed(spec: KVCacheSpec) -> KVCacheSpec:
    """q38 DKV-E (QWEN4_EXP_PD_DRAFT_CACHE): ``spec`` as a prefix-cacheable
    spec carrying the F2 draft bucket tag so the producer caches its MTP draft
    KV while keeping the exact KV-cache grouping of ``non_prefix_cacheable``.
    A spec that is not prefix-cacheable by nature stays ``non_prefix_cacheable``.
    """
    if not spec.prefix_cacheable:
        return non_prefix_cacheable(spec)
    cls = _DRAFT_CACHEABLE.get(type(spec)) or _draft_cacheable_type(type(spec))
    out = cls(
        **{f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.init}
    )
    if not out.prefix_cacheable or getattr(out, "q38_kv_bucket", None) != _DRAFT_BUCKET:
        raise ValueError(
            f"Qwen4Exp could not make {type(spec).__name__} a bucketed "
            "cacheable draft spec"
        )
    return out


def check_draft_cache_config(cfg) -> None:
    """q38 DKV-E: refuse QWEN4_EXP_PD_DRAFT_CACHE=1 where its producer rules
    cannot hold. Called on the F2 producer only."""
    import os

    from vllm_torchtpu import envs as tpu_envs

    problems = []
    if not getattr(cfg.cache_config, "enable_prefix_caching", False):
        problems.append("prefix caching is off on the producer")
    if not tpu_envs.VLLM_TPU_OFFLOAD_DIVERGENT_HITS:
        problems.append("VLLM_TPU_OFFLOAD_DIVERGENT_HITS must be 1 (per-group hits)")
    if not tpu_envs.VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP:
        problems.append(
            "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP must be 1 (an EAGLE drop on the "
            "draft group alone would cut one block off every draft hit)"
        )
    if tpu_envs.VLLM_TPU_KV_DECODE_FAST_PATH:
        problems.append("VLLM_TPU_KV_DECODE_FAST_PATH must be off on the producer")
    if os.environ.get(  # experimental-env-read: DKV-E safety refusal
        "QWEN4_EXP_PD_ZERO_DRAFT_KV", ""
    ).strip() not in ("", "0"):
        problems.append("QWEN4_EXP_PD_ZERO_DRAFT_KV is set")
    if os.environ.get(  # experimental-env-read: DKV-E safety refusal
        "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP", ""
    ).strip() not in ("", "0", "0.0"):
        problems.append("QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP is set")
    if problems:
        raise ValueError("QWEN4_EXP_PD_DRAFT_CACHE=1 refused: " + "; ".join(problems))


def _register_non_prefix_cacheable_types() -> None:
    import inspect

    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        MLAAttentionSpec,
    )

    for cls in (FullAttentionSpec, MLAAttentionSpec, CircularBufferSpec):
        if "prefix_cacheable" not in getattr(cls, "__dataclass_fields__", {}) and (
            inspect.getattr_static(cls, "prefix_cacheable", None) is not None
        ):
            _non_prefix_cacheable_type(cls)
    # q38 DKV-E: the bucketed cacheable draft types (only cacheable spec types).
    for cls in (FullAttentionSpec, MLAAttentionSpec):
        if "prefix_cacheable" not in getattr(cls, "__dataclass_fields__", {}):
            _draft_cacheable_type(cls)


def non_prefix_cacheable(spec: KVCacheSpec) -> KVCacheSpec:
    """Return a non-prefix-cacheable copy of ``spec`` in a distinct bucket type.

    Uses a distinct registered subclass even for specs that already report
    ``prefix_cacheable == False`` (the raw ring) so draft specs never merge
    into target same-type buckets under the GCD KV group-size rule.
    """
    if "prefix_cacheable" in getattr(spec, "__dataclass_fields__", {}):
        out = dataclasses.replace(spec, prefix_cacheable=False)
    else:
        cls = _NON_PREFIX_CACHEABLE.get(type(spec)) or _non_prefix_cacheable_type(
            type(spec)
        )
        out = cls(
            **{
                f.name: getattr(spec, f.name)
                for f in dataclasses.fields(spec)
                if f.init
            }
        )
    if out.prefix_cacheable:
        raise ValueError(
            f"Qwen4Exp could not make {type(spec).__name__} non-prefix-cacheable"
        )
    return out


def _child_transfer_config(child):
    if isinstance(child, dict):
        role = child.get("kv_role")
        return SimpleNamespace(
            kv_connector=child.get("kv_connector"),
            kv_connector_module_path=child.get("kv_connector_module_path"),
            kv_role=role,
            kv_connector_extra_config=child.get("kv_connector_extra_config") or {},
            is_kv_producer=role == "kv_producer",
        )
    return child


def _multi_transfer_children(transfer):
    if getattr(transfer, "kv_connector", None) != MULTI_CONNECTOR:
        return None
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    children = extra.get("connectors") if isinstance(extra, dict) else None
    return children if isinstance(children, list) else None


def _connector_from_transfer(cfg, connector_name: str):
    transfer = getattr(cfg, "kv_transfer_config", None)
    if transfer is None:
        return None
    if getattr(transfer, "kv_connector", None) == connector_name:
        return transfer
    children = _multi_transfer_children(transfer)
    if children is not None:
        for child in children:
            name = (
                child.get("kv_connector")
                if isinstance(child, dict)
                else getattr(child, "kv_connector", None)
            )
            if name == connector_name:
                return _child_transfer_config(child)
    return None


def pd_transfer_config(cfg):
    """Return the Qwen PD connector config (standalone or inside multi)."""
    return _connector_from_transfer(cfg, PD_CONNECTOR)


def pd_transfer_enabled(cfg) -> bool:
    """Whether Qwen PD transfer is configured on ``cfg``."""
    return pd_transfer_config(cfg) is not None


def host_offload_transfer_config(cfg):
    """Return the Raiden host-offload connector config (standalone or multi)."""
    return _connector_from_transfer(cfg, OFFLOAD_CONNECTOR)


def host_offload_enabled(cfg) -> bool:
    """Whether Raiden host-DRAM prefix offload is configured on ``cfg``."""
    return host_offload_transfer_config(cfg) is not None


def _transfer_is_producer(transfer) -> bool:
    if transfer is None:
        return False
    is_prod = getattr(transfer, "is_kv_producer", None)
    if is_prod is not None:
        return bool(is_prod)
    return getattr(transfer, "kv_role", None) == "kv_producer"


def pd_prefill_mtp_producer(cfg) -> bool:
    """Whether ``cfg`` is the flagged PP x TP1 prefill-only MTP K=1 producer."""
    from vllm_torchtpu import (  # experimental-env-read: deployment config
        envs as shared_envs,  # experimental-env-read: shared Raiden pool tags
    )

    if not envs.QWEN4_EXP_PD_DRAFT_KV:
        return False
    if not (
        shared_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER  # experimental-env-read: tags
    ):  # experimental-env-read: shared Raiden pool tags
        return False
    spec = getattr(cfg, "speculative_config", None)
    if (
        spec is None
        or getattr(spec, "method", None) != "mtp"
        or int(getattr(spec, "num_speculative_tokens", 0) or 0) != 1
    ):
        return False
    p = cfg.parallel_config
    if int(getattr(p, "pipeline_parallel_size", 1) or 1) <= 1:
        return False
    if int(getattr(p, "tensor_parallel_size", 1) or 1) != 1:
        return False
    transfer = pd_transfer_config(cfg) or getattr(cfg, "kv_transfer_config", None)
    return _transfer_is_producer(transfer)


_DEFAULT_KV_GROUP_SIZE_RULE = "gcd"


def _auto_kv_group_size_rule(cfg) -> str:
    from .pool_layout import pack_compressed_k_enabled

    p = getattr(cfg, "parallel_config", None)
    if p is not None and int(getattr(p, "pipeline_parallel_size", 1) or 1) > 1:
        return "gcd"
    if pack_compressed_k_enabled(cfg):
        return "min"
    return "gcd"


def ensure_kv_group_size_rule(cfg=None, layout=None) -> None:
    """Install the TPU GCD group-size rule for uniform-page hybrid models."""
    global _DEFAULT_KV_GROUP_SIZE_RULE
    from vllm.v1.core import kv_cache_planning as kcp

    pp = (
        int(
            getattr(getattr(cfg, "parallel_config", None), "pipeline_parallel_size", 1)
            or 1
        )
        if cfg is not None
        else 1
    )
    multi_packed = layout is not None and (
        len({owner for _, owner, _ in getattr(layout, "compressed_owners", ())}) > 1
        or len({owner for _, owner, _ in getattr(layout, "main_owners", ())}) > 1
    )
    if pp > 1 and not multi_packed:
        envs.ensure_default_kv_group_size_rule("gcd")

    already_patched = getattr(kcp, "_tpu_group_size_patch", False)
    if cfg is not None:
        _DEFAULT_KV_GROUP_SIZE_RULE = _auto_kv_group_size_rule(cfg)
    elif not already_patched:
        _DEFAULT_KV_GROUP_SIZE_RULE = "gcd"
    active_rule = (
        envs.TPU_KV_CACHE_GROUP_SIZE_RULE
        if envs.TPU_KV_CACHE_GROUP_SIZE_RULE is not None
        else ("min" if layout is not None else _DEFAULT_KV_GROUP_SIZE_RULE)
    )
    if active_rule != "gcd":
        return
    if already_patched:
        return
    orig = kcp._get_kv_cache_groups_uniform_page_size

    def _get_kv_cache_groups_uniform_page_size_gcd(kv_cache_spec):
        rule = envs.TPU_KV_CACHE_GROUP_SIZE_RULE
        if rule is None:
            rule = _DEFAULT_KV_GROUP_SIZE_RULE
        if rule != "gcd":
            return orig(kv_cache_spec)
        same_type_layers: dict[KVCacheSpec, list[str]] = defaultdict(list)
        for layer_name, layer_spec in kv_cache_spec.items():
            same_type_layers[layer_spec].append(layer_name)
        layer_buckets: list[list[str]] = []
        spec_buckets: list[list[KVCacheSpec]] = []
        for layer_spec, layer_names in same_type_layers.items():
            for names, specs in zip(layer_buckets, spec_buckets):
                if getattr(specs[0], "kv_cache_bucket", None) != getattr(
                    layer_spec, "kv_cache_bucket", None
                ):
                    continue
                try:
                    type(specs[0]).merge([*specs, layer_spec])
                except (AssertionError, ValueError):
                    continue
                names.extend(layer_names)
                specs.append(layer_spec)
                break
            else:
                layer_buckets.append(list(layer_names))
                spec_buckets.append([layer_spec])
        multi = [len(layers) for layers in layer_buckets if len(layers) > 1]
        group_size = math.gcd(*multi) if multi else 1
        grouped_layers: list[list[str]] = []
        for layers in layer_buckets:
            num_groups = math.ceil(len(layers) / group_size)
            for i in range(num_groups):
                grouped_layers.append(layers[i::num_groups])
        return kcp.create_kv_cache_group_specs(kv_cache_spec, grouped_layers)

    kcp._get_kv_cache_groups_uniform_page_size = (
        _get_kv_cache_groups_uniform_page_size_gcd
    )
    kcp._tpu_group_size_patch = True


def use_unified_pool() -> bool:
    """Use the shared architecture policy, including an explicit global override."""
    return unified_kv_layout_enabled_for_architecture("Qwen4ExpForCausalLM")


def num_speculative_tokens(cfg) -> int:
    """Draft tokens verified per step; 0 when speculative decoding is off."""
    spec = getattr(cfg, "speculative_config", None)
    return 0 if spec is None else int(spec.num_speculative_tokens)


def mtp_layer_prefixes(cfg) -> list[str]:
    """Module prefixes of the checkpoint MTP layers the draft model owns.

    Like upstream, MTP layer ``i`` is numbered after the target's layers so its
    cache and forward-context names never collide with a target layer.
    """
    if num_speculative_tokens(cfg) == 0:
        return []
    t = cfg.model_config.hf_text_config
    count = int(getattr(t, "mtp_num_hidden_layers", 0) or 0)
    return [f"mtp.layers.{t.num_hidden_layers + i}" for i in range(count)]


def qsa_ring_rows(t) -> int:
    """Raw indexer-key rows each request owns (TPU eight-row alignment)."""
    return (int(t.indexer_compress_ratio) + 7) // 8 * 8


def max_qsa_speculative_tokens(t) -> int:
    """Largest verify window whose rejected tokens cannot evict ring history.

    The raw ring holds the newest ``rows`` positions modulo ``rows``. After a
    step that wrote ``[c, c + k + 1)`` and accepted at least one token, the
    next step re-reads the partial compression group before its new context
    ``c' >= c + 1``, i.e. positions ``>= c' - ratio + 1``. Every position
    written since lies below ``c' + k``, so no lane aliases while
    ``rows >= k + ratio - 1``.
    """
    return qsa_ring_rows(t) - int(t.indexer_compress_ratio) + 1


def gdn_cache_spec(cfg, tp: int | None = None):
    """Match the existing TPU GDN adapter's private-cache contract.

    ``tp`` describes another engine's ranks (a PD peer's geometry); default
    this engine's.
    """
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator,
        MambaStateShapeCalculator,
    )
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec

    t = cfg.model_config.hf_text_config
    _, ssm_dtype = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        cfg.model_config.dtype,
        cfg.cache_config.mamba_cache_dtype,
        cfg.cache_config.mamba_ssm_cache_dtype,
    )
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        cfg.parallel_config.tensor_parallel_size if tp is None else tp,
        t.linear_num_key_heads,
        t.linear_num_value_heads,
        t.linear_key_head_dim,
        t.linear_value_head_dim,
        t.linear_conv_kernel_dim,
    )
    return MambaSpec(
        block_size=cfg.model_config.max_model_len,
        # The TPU adapter inserts a singleton axis before conv channels.
        shapes=(conv_shape[:-1] + (1, conv_shape[-1]), ssm_shape),
        # The existing non-pooled TPU adapter stores convolution history in
        # FP32; SSM storage follows the resolved upstream cache configuration.
        dtypes=(torch.float32, ssm_dtype),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        # Rollback keeps one whole-state checkpoint block per verify position.
        num_speculative_blocks=num_speculative_tokens(cfg),
    )


def native_cache_specs(
    cfg, tp: int | None = None, *, draft_prefix_cacheable: bool | None = None
) -> dict[str, KVCacheSpec]:
    """Describe model-owned caches before allocating any model weights.

    ``tp`` describes another engine's ranks (a PD peer's geometry).
    ``draft_prefix_cacheable=False`` gives the MTP draft's owners
    non-prefix-cacheable specs; by default only on a prefill-only MTP producer.
    """
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec

    from .attention import get_qsa_cache_specs
    from .ple_geometry import ple_state_shape

    resolved_tp = cfg.parallel_config.tensor_parallel_size if tp is None else tp
    draft_cache_mode: bool | str
    if draft_prefix_cacheable is None:
        draft_cache_mode = not pd_prefill_mtp_producer(cfg)
        if not draft_cache_mode:
            from .pd_staging import draft_cache_enabled

            if draft_cache_enabled():
                # q38 DKV-E: the F2 producer caches its draft KV, bucketed.
                check_draft_cache_config(cfg)
                draft_cache_mode = "bucketed"
    else:
        draft_cache_mode = draft_prefix_cacheable
    t = cfg.model_config.hf_text_config
    main, auxiliary = get_qsa_cache_specs(t, resolved_tp, cfg.cache_config.cache_dtype)
    specs: dict[str, KVCacheSpec] = {}

    def add_qsa(prefix, cacheable: bool | str = True):
        if cacheable == "bucketed":  # q38 DKV-E (draft_cacheable_bucketed)
            wrap = draft_cacheable_bucketed
        else:
            wrap = (lambda spec: spec) if cacheable else non_prefix_cacheable
        specs[prefix + ".self_attn"] = wrap(main)
        specs.update(
            {
                prefix + ".self_attn." + role: wrap(spec)
                for role, spec in auxiliary.items()
            }
        )

    for index, layer_type in enumerate(t.layer_types):
        prefix = f"model.layers.{index}"
        if layer_type == "linear_attention":
            specs[prefix + ".linear_attn"] = gdn_cache_spec(cfg, resolved_tp)
        else:
            add_qsa(prefix)
        if index + 1 in t.ple_layer_ids:
            specs[prefix + ".ple"] = MambaSpec(
                block_size=cfg.model_config.max_model_len,
                shapes=(ple_state_shape(t),),
                dtypes=(torch.bfloat16,),
                tp_replicated=True,
                mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
                # PLE conv history checkpoints per verify position, like GDN.
                num_speculative_blocks=num_speculative_tokens(cfg),
            )
    # The MTP draft's full-attention QSA layers own ordinary request pages in
    # the same native pool (main KV, compressed keys and raw ring). On a
    # prefill-only MTP producer, draft KV stays out of the prefix cache.
    for prefix in mtp_layer_prefixes(cfg):
        add_qsa(prefix, cacheable=draft_cache_mode)
    return specs


def check_producer_draft_grouping(cfg, model_specs, model_groups) -> None:
    """Ensure the producer's MTP draft does not alter the target's KV grouping.

    Draft owners must sit in groups of their own so target groups retain their
    original size without collapsing pipeline-stage pool efficiency.
    """
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    mixed = [
        list(g.layer_names)
        for g in model_groups
        if any(n.startswith("mtp.") for n in g.layer_names)
        and not all(n.startswith("mtp.") for n in g.layer_names)
    ]
    target_specs = {n: s for n, s in model_specs.items() if not n.startswith("mtp.")}
    without = get_kv_cache_groups(cfg, dict(target_specs))
    size_without = max(len(g.layer_names) for g in without)
    size_with = max(
        len(g.layer_names)
        for g in model_groups
        if not any(n.startswith("mtp.") for n in g.layer_names)
    )
    if mixed or size_with != size_without:
        raise ValueError(
            "Qwen4Exp prefill MTP producer draft changed KV-cache grouping "
            f"(target group size {size_without} -> {size_with}; groups mixing draft "
            f"and target owners: {mixed[:2]}); draft specs must stay in distinct "
            "buckets (config.non_prefix_cacheable)"
        )


QSA_LAYER_TYPES = ("full_attention", "qwen_sparse_attention", "indexed_attention")


def first_qsa_layer_index(layer_types) -> int:
    """Return the 0-based index of the first QSA attention layer."""
    return next(i for i, kind in enumerate(layer_types) if kind in QSA_LAYER_TYPES)


def resolve_qsa_kv_cache_layout(cfg):
    """Return the resolved KV cache layout, defaulting to QSA's BLHNC layout."""
    from vllm.v1.kv_cache_interface import KVCacheLayout

    cache_cfg = getattr(cfg, "cache_config", None)
    get_layout = getattr(cache_cfg, "get_resolved_kv_cache_layout", None)
    if get_layout is not None and getattr(cache_cfg, "kv_cache_layout", None):
        return get_layout()
    return KVCacheLayout.BLHNC


def get_qsa_kv_cache_bytes_per_block(groups, cfg) -> int:
    """Compute per-block KV cache bytes across 1-arg and 2-arg vLLM signatures."""
    import inspect
    from collections.abc import Callable

    from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block

    fn: Callable[..., int] = _get_kv_cache_bytes_per_block
    if len(inspect.signature(_get_kv_cache_bytes_per_block).parameters) >= 2:
        return fn(groups, resolve_qsa_kv_cache_layout(cfg))
    return fn(groups)


def _stage_bytes_per_block(cfg, groups, specs) -> int:
    """Bytes one block ID takes on the busiest pipeline stage."""
    from vllm.v1.core.kv_cache_planning import _project_kv_cache_groups_to_worker

    size = int(getattr(cfg.parallel_config, "pipeline_parallel_size", 1) or 1)
    if size == 1:
        return get_qsa_kv_cache_bytes_per_block(groups, cfg)
    from vllm.distributed.utils import get_pp_indices

    from .pp import owns_cache

    num_layers = cfg.model_config.hf_text_config.num_hidden_layers
    worst = 0
    for rank in range(size):
        layers = range(*get_pp_indices(num_layers, rank, size))
        local = {
            name: spec
            for name, spec in specs.items()
            if owns_cache(name, layers, rank == size - 1)
        }
        projected = _project_kv_cache_groups_to_worker(groups, local)
        worst = max(worst, get_qsa_kv_cache_bytes_per_block(projected, cfg))
    return worst


def pool_graph_copies() -> int:
    """Extra pool-sized buffers to reserve per compiled forward; none by default."""
    return max(0, int(envs.QWEN4_EXP_POOL_GRAPH_COPIES))


def pool_headroom_bytes() -> int:
    override = envs.QWEN4_EXP_POOL_HEADROOM_BYTES
    return max(0, POOL_HEADROOM_BYTES if override is None else int(override))


def native_cache_capacity(cfg, specs=None, layout=None):
    """Size scheduler block IDs with the same upstream planner used at runtime."""
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    ensure_kv_group_size_rule(cfg, layout)
    specs = native_cache_specs(cfg) if specs is None else specs
    groups = get_kv_cache_groups(cfg, specs)
    blocks_per_request = sum(
        group.kv_cache_spec.max_num_blocks_per_req(cfg, cfg.model_config.max_model_len)
        for group in groups
    )
    # One null block is reserved by the scheduler's pool.
    pages = 1 + cfg.scheduler_config.max_num_seqs * blocks_per_request
    bytes_per_block = _stage_bytes_per_block(cfg, groups, specs)
    # QWEN4_EXP_MAX_POOL_BYTES (env override or model plan; unset -> 48 GiB);
    # 0 leaves it uncapped.
    env_max = envs.QWEN4_EXP_MAX_POOL_BYTES
    max_pool_bytes = (
        env_max if env_max is not None else plan.value("QWEN4_EXP_MAX_POOL_BYTES")
    )
    max_pool_bytes = 48 * 1024**3 if max_pool_bytes is None else int(max_pool_bytes)
    if bytes_per_block > 0 and max_pool_bytes > 0:
        max_pages = max_pool_bytes // bytes_per_block
        from .pool_layout import merge_compressed_k_enabled, pooled_cache_specs

        if (layout is not None and layout.merged_compressed) or (
            layout is None and merge_compressed_k_enabled()
        ):
            # The carriers append one page of compressed keys per `cols`
            # scheduler pages (Qwen4ExpPooledCache._materialize).
            merged_layout = pooled_cache_specs(cfg)[0] if layout is None else layout
            cols = merged_layout.compressed_columns_per_page
            total = max_pages
            max_pages = total * cols // (cols + 1)
            while max_pages + merged_layout.compressed_region_pages(max_pages) > total:
                max_pages -= 1
        if max_pages > 1:
            if int(envs.QWEN4_EXP_STATIC_POOL_FILL) > 0:
                pages = max(pages, max_pages)
            else:
                pages = min(pages, max_pages)
    return pages


# Default reserve beside the pool (and its graph-time copies) for
# activations and the program regions of every compiled bucket. The
# 8192-token profiling forward needs ~1.3 GiB of non-pool temporaries; with
# one graph copy this plans ~36.6 GiB on v7x, the 36 GiB pool already
# serving AgentX.
POOL_HEADROOM_BYTES = 6 * 1024**3


def hbm_pool_sizing(cfg) -> bool:
    """Size the unified pool from profiled HBM instead of a static formula.

    The default for the unified pool. ``QWEN4_EXP_POOL_SIZING=static``, PD
    engines, and an explicit ``--num-gpu-blocks-override`` keep
    ``native_cache_capacity``. Standalone host offload keeps HBM sizing.
    """
    return (
        use_unified_pool()
        and not pd_transfer_enabled(cfg)
        and getattr(cfg.cache_config, "num_gpu_blocks_override", None) is None
        and envs.QWEN4_EXP_POOL_SIZING.strip().lower() != "static"
    )


def pooled_pool_blocks(
    bytes_per_block: int,
    *,
    cap_available: int,
    physical_available: int,
    min_blocks: int,
) -> int:
    """Unified pool blocks that fit the measured HBM.

    ``cap_available``: bytes free under ``gpu_memory_utilization`` with no
    pool allocated; ``physical_available``: bytes free on the device. The
    pool plus the headroom must fit both: the pooled ops donate the pool and
    write it back with ``copy_``, so the compiled forward aliases its pool
    input to its output and holds a single pool. ``QWEN4_EXP_MAX_POOL_BYTES``
    (env or model plan) caps the pool when nonzero.
    """
    headroom = pool_headroom_bytes()
    graph_copies = pool_graph_copies()
    budget = min(
        cap_available - headroom,
        (physical_available - headroom) // (1 + graph_copies),
    )
    env_cap = envs.QWEN4_EXP_MAX_POOL_BYTES
    cap = (
        int(env_cap)
        if env_cap is not None
        else int(plan.value("QWEN4_EXP_MAX_POOL_BYTES") or 0)
    )
    if cap > 0:
        budget = min(budget, cap)
    blocks = max(0, budget) // bytes_per_block
    if blocks < min_blocks:
        raise ValueError(
            f"Qwen4Exp unified pool fits {blocks} blocks in the measured HBM "
            f"(cap_available={cap_available}, physical={physical_available}, "
            f"headroom={headroom}, graph copies={graph_copies}), fewer "
            f"than the {min_blocks} one max_model_len request needs; lower "
            "max_model_len or the headroom"
        )
    return blocks


def check_merged_hit_unit(layout, unit: int | None) -> None:
    """Refuse merged compressed keys with prefix hits inside a block.

    A hit inside a block copy-on-writes the shared tail's main-KV page; with
    QWEN4_EXP_MERGE_COMPRESSED_K the block's keys sit in another page's key
    region, which that page copy leaves behind.
    """
    if layout.merged_compressed and unit not in (None, layout.block_size):
        raise ValueError(
            f"QWEN4_EXP_MERGE_COMPRESSED_K=1 refuses --prefix-match-unit={unit} "
            f"below the {layout.block_size}-token block"
        )


def _apply_tail_fold_unit(
    cache_config, mamba_block_size: int, vllm_config=None
) -> None:
    """VLLM_TPU_MAMBA_TAIL_FOLD_UNIT: hash prompts at the fold unit.

    The fold checkpoints the Mamba state at the prompt's last unit boundary,
    and prefix hits must land on the same boundaries, so the unit is also the
    prefix-match unit. Set it when the launch leaves ``--prefix-match-unit``
    unset; any other explicit value is kept and the fold's guard then turns
    the fold off with a warning (mamba_tail_fold.py).

    When context parallelism keeps the fold off (``vllm_config`` given and
    ``fold_blocked_by_context_parallel``), the unit is not applied either:
    without the fold, a sub-block hash under main-KV DCP only adds prefill
    steps. The hash then differs from the physical Mamba block, so the
    split runs on the 1024-token scheduler block: a hit that ends inside it
    costs a short chunk to the next boundary, and the prompt's 256-unit
    checkpoint costs another short chunk before the tail (c32 za9x:
    ~1400 extra small prefill steps per 1800 s, ~4% of wall).
    ``VLLM_TPU_MAMBA_TAIL_FOLD_UNIT_CP=1`` keeps the old behavior.
    """
    from vllm_torchtpu.models.qwen4_exp.experimental.mamba_tail_fold import (
        fold_blocked_by_context_parallel,
        fold_unit,
    )

    if (
        not envs.VLLM_TPU_MAMBA_TAIL_FOLD
        or envs.VLLM_TPU_MAMBA_TAIL_FOLD_UNIT <= 0
        or not cache_config.enable_prefix_caching
        or cache_config.mamba_cache_mode != "align"
    ):
        return
    if vllm_config is not None and not envs.VLLM_TPU_MAMBA_TAIL_FOLD_UNIT_CP:
        from .pool_layout import main_kv_dcp

        reason = fold_blocked_by_context_parallel(vllm_config, main_kv_dcp())
        if reason is not None:
            logger.info(
                "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT=%d not applied: the fold is off "
                "(%s), prefix hits stay at the Mamba block (%d).",
                envs.VLLM_TPU_MAMBA_TAIL_FOLD_UNIT,
                reason,
                mamba_block_size,
            )
            return
    unit = fold_unit(mamba_block_size)
    if unit == mamba_block_size:
        return
    if getattr(cache_config, "prefix_match_unit", None) is None:
        cache_config.prefix_match_unit = unit
        logger.info(
            "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT=%d: prefix_match_unit set to %d "
            "(Mamba block %d).",
            unit,
            unit,
            mamba_block_size,
        )


class TPUQwen4ExpConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config):
        # Reuse upstream's text/config normalization, including removal of
        # mrope even though this class truthfully does not support vision.
        # Upstream refuses pipeline parallelism because its non-first ranks
        # never see the raw input_ids the n-gram PLE lookup needs. The TPU
        # runner passes input_ids to every stage and Qwen4ExpAdapter builds
        # the n-gram context for every stage, so run its other checks at PP1;
        # validate_config admits the TPU pipeline shape.
        parallel = vllm_config.parallel_config
        has_pp = hasattr(parallel, "pipeline_parallel_size")
        stages = getattr(parallel, "pipeline_parallel_size", 1)
        if has_pp:
            parallel.pipeline_parallel_size = 1
        try:
            Qwen4ExpForCausalLMConfig.verify_and_update_config(vllm_config)
        finally:
            if has_pp:
                parallel.pipeline_parallel_size = stages
        # vLLM >=0.34 deprecated --mamba-cache-mode and leaves it as "none"
        # until HybridAttentionMambaModelConfig runs later in VllmConfig.
        if (
            vllm_config.cache_config.enable_prefix_caching
            and vllm_config.cache_config.mamba_cache_mode == "none"
        ):
            vllm_config.cache_config.mamba_cache_mode = "align"
        plan.bind(vllm_config)
        validate_config(vllm_config)
        # Served on every agentx config: each worker pinned to its chip's node
        # after warmup. A default only: the user can still set it to false.
        vllm_config.additional_config.setdefault(cpu_pinning.KEY, True)
        # The served reference default: reuse a recorded KV budget within 1%
        # so restarts keep the compile hash. VLLM_TPU_KV_BUDGET_PIN_TOLERANCE
        # still overrides it.
        vllm_config.additional_config.setdefault(kv_budget_pin.KEY, 0.01)
        if plan.value("PLE_CPU_OFFLOAD"):
            # Host PLE lookup stays eager; its device producer and decoder
            # consumers use the existing piecewise compilation backend.
            compilation = vllm_config.compilation_config
            if compilation.splitting_ops is None:
                compilation.splitting_ops = []
            ops = ["qwen4_exp::host_lookup"]
            if plan.value("VLLM_TPU_PLE_HOST_OVERLAP"):
                ops += [
                    "qwen4_exp::host_lookup_start",
                    "qwen4_exp::host_lookup_finish",
                ]
            for op in ops:
                if op not in compilation.splitting_ops:
                    compilation.splitting_ops.append(op)
        vllm_config.cache_config.kv_cache_layout = "BLHNC"
        if use_unified_pool():
            from .pool_layout import pooled_cache_specs

            layout, specs = pooled_cache_specs(vllm_config)
            vllm_config.cache_config.block_size = layout.block_size
            # Upstream reserves this override for prefix caching. The model's
            # native pool specs carry the physical state-page span themselves.
            vllm_config.cache_config.mamba_block_size = (
                layout.block_size
                if vllm_config.cache_config.enable_prefix_caching
                else None
            )
            vllm_config.cache_config.mamba_page_size_padded = layout.page_bytes
            _apply_tail_fold_unit(
                vllm_config.cache_config, layout.block_size, vllm_config
            )
            check_merged_hit_unit(
                layout, getattr(vllm_config.cache_config, "prefix_match_unit", None)
            )
            ensure_kv_group_size_rule(vllm_config)
            if hbm_pool_sizing(vllm_config):
                # Workers report the pool budget after profiling
                # (Qwen4ExpPooledCache.memory_budget); vLLM plans the blocks.
                return
            pages = native_cache_capacity(vllm_config, specs, layout=layout)
        else:
            pages = native_cache_capacity(vllm_config)
        if vllm_config.cache_config.num_gpu_blocks_override not in (None, pages):
            raise ValueError(f"Qwen4Exp S1 fixes native capacity to {pages} blocks")
        vllm_config.cache_config.num_gpu_blocks_override = pages


def check_main_kv_dcp(
    tp: int, num_key_value_heads: int, unified: bool, dcp: int | None = None
) -> None:
    """The QSA main-KV split over TP rank groups sharing a KV head: the group
    size divides TP / num_kv_heads (2 or 4 at TP8 with 2 heads)."""
    from .pool_layout import MAIN_KV_DCP_ENV, main_kv_dcp

    dcp = max(main_kv_dcp(), 2) if dcp is None else int(dcp)
    head_ranks = tp // max(int(num_key_value_heads), 1)
    if not unified or tp < dcp or tp % dcp:
        raise ValueError(
            f"{MAIN_KV_DCP_ENV}={dcp} needs the unified pool and "
            f"tensor_parallel_size divisible by {dcp}, got tp={tp}"
        )
    if head_ranks < dcp or head_ranks % dcp:
        raise ValueError(
            f"{MAIN_KV_DCP_ENV}={dcp} needs a group of {dcp} TP ranks sharing "
            "one KV head (tensor_parallel_size divisible by "
            f"{dcp} * num_key_value_heads), got tensor_parallel_size={tp}, "
            f"num_key_value_heads={num_key_value_heads}"
        )


def validate_config(cfg):
    m, p, c, s = (
        cfg.model_config,
        cfg.parallel_config,
        cfg.cache_config,
        cfg.scheduler_config,
    )
    t = m.hf_text_config
    pooled = use_unified_pool()
    quant = m.hf_config.quantization_config
    # Model dimensions are input data. Only actual implementation contracts
    # belong here; do not admit a single checkpoint by matching its literals.
    positive = (
        "hidden_size",
        "num_hidden_layers",
        "hc_count",
        "hc_lowrank",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "indexer_n_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "heads_per_ngram",
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "max_position_embeddings",
    )
    if any(getattr(t, field) <= 0 for field in positive):
        raise ValueError("Qwen4Exp model geometry dimensions must be positive")
    if (
        len(t.layer_types) != t.num_hidden_layers
        or any(
            kind not in (*QSA_LAYER_TYPES, "linear_attention") for kind in t.layer_types
        )
        or not any(kind in QSA_LAYER_TYPES for kind in t.layer_types)
        or any(not 1 <= layer <= t.num_hidden_layers for layer in t.ple_layer_ids)
    ):
        raise ValueError(
            "Qwen4Exp layer geometry requires valid layer types and one-based PLE IDs"
        )
    if (
        t.hc_count <= 1
        or t.output_gate_type != "sigmoid"
        or t.hidden_act != "silu"
        or t.attention_bias
        or t.num_experts_per_tok > t.num_experts
    ):
        raise ValueError(
            "Qwen4Exp requires HC, sigmoid gates, SiLU and unbiased "
            "projections with valid top-k"
        )
    # transformers >= 5.19 ships Qwen4ExpTextConfig without these two fields
    # (the checkpoint does not set them); their absence means MoE everywhere.
    if getattr(t, "decoder_sparse_step", 1) != 1 or getattr(t, "mlp_only_layers", None):
        raise ValueError(
            "Qwen4Exp TPU currently requires routed MoE in every decoder layer"
        )
    tp = p.tensor_parallel_size
    if tp <= 0 or p.data_parallel_size <= 0:
        raise ValueError("Qwen4Exp parallel sizes must be positive")
    expert_shards = tp * p.data_parallel_size if p.enable_expert_parallel else 1
    if (
        t.num_experts % expert_shards
        or (not p.enable_expert_parallel and t.moe_intermediate_size % tp)
        or t.shared_expert_intermediate_size % tp
    ):
        raise ValueError(
            "Qwen4Exp experts and intermediate must divide their parallel groups"
        )
    if (
        t.linear_num_key_heads % tp
        or t.linear_num_value_heads % tp
        or t.linear_num_value_heads % t.linear_num_key_heads
    ):
        raise ValueError(
            "Qwen4Exp GDN requires integral TP heads and value/key head groups"
        )
    # The selected GDN prefill loader slices whole 128-lane head tiles.
    # The private-state wrapper also requires non-empty convolution history.
    if (
        t.linear_key_head_dim % 128
        or t.linear_value_head_dim % 128
        or t.linear_conv_kernel_dim <= 1
    ):
        raise ValueError(
            "Qwen4Exp GDN requires head dimensions divisible by 128 and conv kernel > 1"
        )
    if (
        t.num_attention_heads % t.num_key_value_heads
        or t.num_attention_heads % tp
        or (
            t.num_key_value_heads % tp
            if t.num_key_value_heads >= tp
            else tp % t.num_key_value_heads
        )
    ):
        raise ValueError(
            "Qwen4Exp QSA requires integral query/KV head sharding or replication"
        )
    rope_params = getattr(t, "rope_parameters", None)
    partial_rotary_factor = (
        rope_params["partial_rotary_factor"]
        if isinstance(rope_params, dict) and "partial_rotary_factor" in rope_params
        else t.partial_rotary_factor
    )
    rotary_dim = int(t.head_dim * partial_rotary_factor)
    theta = t.rope_parameters["rope_theta"]
    if (
        t.indexer_kv_heads != 1
        or c.block_size % t.indexer_compress_ratio
        or t.indexer_budget % t.indexer_compress_ratio
        or rotary_dim <= 0
        or rotary_dim % 2
        or rotary_dim > min(t.head_dim, t.indexer_head_dim)
        or not math.isfinite(theta)
        or theta <= 0
        or not math.isfinite(t.rms_norm_eps)
        or t.rms_norm_eps <= 0
        or (c.cache_dtype in ("fp8", "fp8_e4m3") and t.head_dim % 2)
    ):
        raise ValueError(
            "Qwen4Exp QSA geometry violates compression, RoPE or FP8 packing "
            "constraints"
        )
    if m.max_model_len > t.max_position_embeddings:
        raise ValueError("Qwen4Exp context exceeds model position capacity")
    if (
        t.ngram_size < 2
        or t.ple_embed_dim % ((t.ngram_size - 1) * t.heads_per_ngram)
        or t.ple_embed_dim % 4
        or t.ple_conv_kernel_size <= 1
        or not isinstance(t.eos_token_id, int)
    ):
        raise ValueError(
            "Qwen4Exp PLE geometry requires complete heads, packed words and "
            "convolution history"
        )
    if (
        m.quantization != "fp8"
        or quant["quant_method"] != "fp8"
        or quant["weight_block_size"] != [128, 128]
        or quant["activation_scheme"] != "dynamic"
    ):
        raise ValueError("Qwen4Exp TPU S1 requires the block128 FP8 checkpoint")
    # use_sequence_parallel_moe is derived by upstream before this model
    # hook. TPU's existing platform_activation patch disables it afterward;
    # rejecting that intermediate property would block every mixed TP/DP.
    pp = int(p.pipeline_parallel_size or 1)
    if (
        p.prefill_context_parallel_size != 1
        or p.decode_context_parallel_size != 1
        or p.enable_dbo
        or p.enable_eplb
        or p.expert_placement_strategy != "linear"
        or p.enable_elastic_ep
    ):
        raise ValueError(
            "Qwen4Exp TPU requires PCP1/DCP1, "
            "linear expert placement and no DBO/EPLB/elastic EP"
        )
    if pp != 1:
        from .pool_layout import pack_compressed_k_enabled

        if pp < 1 or p.data_parallel_size != 1:
            raise ValueError(
                "Qwen4Exp TPU requires PP/CP1 with DP>1 "
                "(pipeline parallelism requires TP1 stages with DP1)"
            )
        if (
            not pooled
            or tp != 1
            or pack_compressed_k_enabled(cfg)
            or (cfg.speculative_config is not None and not pd_prefill_mtp_producer(cfg))
        ):
            raise ValueError(
                "Qwen4Exp TPU pipeline parallelism requires TP1 stages, "
                "the unified pool with QWEN4_EXP_PACK_COMPRESSED_K=0, and MTP "
                "off (or prefill-only MTP K=1 on a PD producer with "
                "QWEN4_EXP_PD_DRAFT_KV=1)"
            )
    from .pool_layout import main_kv_dcp

    # The QSA main-KV split over TP rank pairs is this model's own path (vLLM's
    # decode_context_parallel_size stays 1, rejected above): it shards the
    # unified pool's main-KV pages, so it needs that pool and pairs of ranks.
    if main_kv_dcp() > 1:
        check_main_kv_dcp(
            p.tensor_parallel_size, t.num_key_value_heads, use_unified_pool()
        )
    # SparseCore top-k writes 16-lane vectors; this is a kernel boundary,
    # independent of checkpoint head counts and compression geometry.
    block_topk = t.indexer_budget // t.indexer_compress_ratio
    if c.block_size // t.indexer_compress_ratio % 2:
        raise ValueError("Qwen4Exp BF16 index pages require pairs of compressed rows")
    if block_topk % 16 or not 16 <= block_topk <= 4096:
        raise ValueError(
            "Qwen4Exp StreamIndex top-k must be aligned to 16 in [16,4096]"
        )
    if c.cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
        raise ValueError(
            "Qwen4Exp QSA requires BF16 or per-tensor FP8 E4M3 KV (auto, "
            "bfloat16, fp8, fp8_e4m3)"
        )
    # Request slots are sized from max_num_seqs and checked against HBM in
    # Qwen4ExpCache.allocate. Active work remains bounded by the token budget;
    # the initial 64-slot bring-up was a test configuration, not a kernel cap.
    if (
        m.dtype != torch.bfloat16
        or c.block_size != 128
        or not 1 <= s.max_num_batched_tokens <= envs.QWEN4_EXP_MAX_STEP_TOKENS
        or s.max_num_seqs < 1
    ):
        raise ValueError(
            "Qwen4Exp TPU S1 requires BF16/P128, step<="
            f"{envs.QWEN4_EXP_MAX_STEP_TOKENS} (QWEN4_EXP_MAX_STEP_TOKENS) and "
            "positive max_num_seqs"
        )
    if m.max_model_len < 128:
        raise ValueError(
            "Qwen4Exp TPU S1 requires context>=128 for full activation profiling"
        )
    if (
        (c.enable_prefix_caching and not pooled)
        or s.disable_hybrid_kv_cache_manager
        or cfg.lora_config is not None
        or (
            c.kv_cache_memory_bytes is not None and (not pooled or hbm_pool_sizing(cfg))
        )
    ):
        raise ValueError(
            "Qwen4Exp TPU requires profiled hybrid caches (kv_cache_memory_bytes only "
            "with a statically sized unified pool), APC only with unified pool, "
            "and no LoRA"
        )
    if cfg.speculative_config is not None:
        validate_mtp_config(cfg)
    validate_gdn_window_factored()
    if envs.VLLM_TPU_GDN_WINDOW_LOG:
        validate_gdn_window_log(cfg)
    if cfg.kv_transfer_config is not None:
        _validate_kv_transfer_config(cfg, pooled)
    if pooled and c.enable_prefix_caching and c.mamba_cache_mode != "align":
        raise ValueError("Qwen4Exp unified pool requires mamba_cache_mode='align'")
    offload = bool(plan.value("PLE_CPU_OFFLOAD"))
    from .ple_geometry import ple_vocab_rows

    ple_width = t.ple_embed_dim // ((t.ngram_size - 1) * t.heads_per_ngram)
    ple_rows = [ple_vocab_rows(t, layer - 1) for layer in sorted(set(t.ple_layer_ids))]
    for rows in ple_rows:
        if (
            rows % tp
            or (rows // tp * ple_width) % 128
            or rows >= 2**31
            or rows // tp * ple_width // 128 >= 2**31
        ):
            raise ValueError(
                "Qwen4Exp PLE table must fit aligned embedding shards and INT32 indices"
            )
    if offload and len(ple_rows) > 1:
        raise ValueError(
            "Qwen4Exp host offload currently requires at most one PLE layer"
        )
    if offload:
        if p.nnodes != 1 or p.data_parallel_size_local != p.data_parallel_size:
            raise ValueError("Qwen4Exp host PLE requires local DP on one host")
        # BF16 upper bound, including all DP replicas for private TP tables.
        # The 8-worker loader has measured ~135GiB of aggregate peak RSS
        # beyond PLE staging; reserve160GiB as a conservative launch allowance.
        copies = p.data_parallel_size
        required = sum(ple_rows) * ple_width * 2 * copies + 160 * 1024**3
        available = host_available_memory()
        if required > available:
            raise ValueError(
                f"Qwen4Exp host PLE capacity estimate needs {required} bytes "
                f"including loader allowance; only {available} bytes available."
            )


def validate_mtp_config(cfg):
    """Admit only the checkpoint's native MTP draft on the unified pool.

    GDN and PLE roll back rejected drafts by selecting a per-position state
    checkpoint block, which only the unified pool allocates; the compact
    (non-pooled) cache has no checkpoint slots. The draft shares the target's
    TP layout (embeddings, LM head and QSA head sharding).
    """
    spec = cfg.speculative_config
    t = cfg.model_config.hf_text_config
    p = cfg.parallel_config
    k = int(spec.num_speculative_tokens or 0)
    draft_tp = getattr(spec, "draft_tensor_parallel_size", None)
    mtp = getattr(t, "mtp", None) or {}
    mtp_types = list(mtp.get("layer_types", ["full_attention"]))
    if spec.method != "mtp":
        raise ValueError(
            f"Qwen4Exp TPU speculative decoding supports only method='mtp', "
            f"got {spec.method!r}"
        )
    if not use_unified_pool():
        raise ValueError("Qwen4Exp MTP requires the unified block pool")
    if (
        int(getattr(t, "mtp_num_hidden_layers", 0) or 0) != 1
        or len(mtp_types) != 1
        or mtp_types[0] not in QSA_LAYER_TYPES
    ):
        raise ValueError(
            "Qwen4Exp TPU MTP requires exactly one full-attention MTP layer"
        )
    if getattr(t, "mtp_use_dedicated_embeddings", False):
        raise ValueError("Qwen4Exp TPU MTP shares the target embeddings and LM head")
    if not 1 <= k <= max_qsa_speculative_tokens(t):
        raise ValueError(
            "Qwen4Exp MTP num_speculative_tokens must be in "
            f"[1, {max_qsa_speculative_tokens(t)}] so rejected drafts cannot "
            "evict QSA raw-ring history"
        )
    if draft_tp not in (None, p.tensor_parallel_size):
        raise ValueError(
            "Qwen4Exp MTP requires draft_tensor_parallel_size equal to the "
            "target tensor_parallel_size"
        )
    if p.data_parallel_size != 1:
        raise ValueError("Qwen4Exp TPU MTP currently requires data_parallel_size=1")
    if getattr(cfg.cache_config, "mamba_cache_mode", "none") not in ("none", "align"):
        raise ValueError("Qwen4Exp MTP requires mamba_cache_mode 'none' or 'align'")


def _validate_pd_transfer(cfg, transfer, pooled: bool) -> None:
    p, c = cfg.parallel_config, cfg.cache_config
    role = getattr(transfer, "kv_role", None)
    module_path = getattr(transfer, "kv_connector_module_path", None)
    if (
        not pooled
        or module_path not in (None, PD_CONNECTOR_MODULE)
        or c.cache_dtype not in ("fp8", "fp8_e4m3")
        or role not in ("kv_producer", "kv_consumer", "kv_both")
    ):
        raise ValueError(
            "Qwen4Exp PD requires the unified pool, FP8 KV cache, and "
            f"{PD_CONNECTOR} with a valid kv_role"
        )
    if cfg.speculative_config is not None:
        is_prod = _transfer_is_producer(transfer)
        decode_only_mtp = (
            not is_prod
            and int(p.pipeline_parallel_size or 1) == 1
            and int(p.tensor_parallel_size or 1) > 1
        )
        if not (decode_only_mtp or pd_prefill_mtp_producer(cfg)):
            raise ValueError(
                "Qwen4Exp PD requires MTP off (MTP is admitted only on a "
                "staged TP>1 decode or a flagged PP TP1 K=1 producer)"
            )


def _validate_offload_transfer(cfg, transfer, pooled: bool) -> None:
    c = cfg.cache_config
    if not pooled:
        raise ValueError("Qwen4Exp host offload requires the unified pool")
    role = getattr(transfer, "kv_role", None)
    module_path = getattr(transfer, "kv_connector_module_path", None)
    if role != "kv_both" or module_path not in (None, OFFLOAD_CONNECTOR_MODULE):
        raise ValueError(
            f"Qwen4Exp host offload requires kv_role='kv_both' and {OFFLOAD_CONNECTOR}"
        )
    if not c.enable_prefix_caching:
        raise ValueError("Qwen4Exp host offload requires prefix caching")
    if getattr(c, "mamba_cache_mode", "none") != "align":
        raise ValueError("Qwen4Exp host offload requires mamba_cache_mode='align'")
    extra = getattr(transfer, "kv_connector_extra_config", None)
    extra = extra if isinstance(extra, dict) else {}
    cpu_bytes = extra.get("cpu_bytes_to_use")
    if (
        isinstance(cpu_bytes, bool)
        or not isinstance(cpu_bytes, (int, float))
        or cpu_bytes <= 0
    ):
        raise ValueError("Qwen4Exp host offload requires positive cpu_bytes_to_use")
    if extra.get("blocks_per_chunk") not in (None, 1) or (
        extra.get("block_size") is not None
    ):
        raise ValueError(
            "Qwen4Exp host offload moves one pool page per block "
            "(leave blocks_per_chunk=1 and block_size unset)"
        )
    if int(getattr(envs, "QWEN4_EXP_PP_LOGICAL_BLOCKS_FACTOR", 1)) != 1:
        raise ValueError(
            "Qwen4Exp host offload does not support "
            "QWEN4_EXP_PP_LOGICAL_BLOCKS_FACTOR != 1"
        )


def _validate_kv_transfer_config(cfg, pooled: bool) -> None:
    transfer = cfg.kv_transfer_config
    connector = getattr(transfer, "kv_connector", None)
    if connector == PD_CONNECTOR:
        _validate_pd_transfer(cfg, transfer, pooled)
        return
    if connector == OFFLOAD_CONNECTOR:
        _validate_offload_transfer(cfg, transfer, pooled)
        return
    if connector == MULTI_CONNECTOR:
        module_path = getattr(transfer, "kv_connector_module_path", None)
        role = getattr(transfer, "kv_role", None)
        children = _multi_transfer_children(transfer)
        if (
            module_path not in (None, MULTI_CONNECTOR_MODULE)
            or role != "kv_producer"
            or children is None
            or len(children) != 2
        ):
            raise ValueError(
                "Qwen4Exp TPUMultiConnector admits a PD producer with "
                f"{OFFLOAD_CONNECTOR} only"
            )
        wrapped = [_child_transfer_config(ch) for ch in children]
        by_name = {getattr(ch, "kv_connector", None): ch for ch in wrapped}
        if (
            set(by_name) != {PD_CONNECTOR, OFFLOAD_CONNECTOR}
            or getattr(by_name[PD_CONNECTOR], "kv_role", None) != "kv_producer"
        ):
            raise ValueError(
                "Qwen4Exp TPUMultiConnector admits a PD producer with "
                f"{OFFLOAD_CONNECTOR} only"
            )
        _validate_pd_transfer(cfg, by_name[PD_CONNECTOR], pooled)
        _validate_offload_transfer(cfg, by_name[OFFLOAD_CONNECTOR], pooled)
        return
    raise ValueError(
        f"Qwen4Exp PD requires {PD_CONNECTOR}, {OFFLOAD_CONNECTOR}, or "
        f"{MULTI_CONNECTOR}, got {connector!r}"
    )


def validate_gdn_window_factored() -> None:
    """VLLM_TPU_GDN_WINDOW_FACTORED runs on the GDN window log only."""
    if envs.VLLM_TPU_GDN_WINDOW_FACTORED and not envs.VLLM_TPU_GDN_WINDOW_LOG:
        raise ValueError(
            "VLLM_TPU_GDN_WINDOW_FACTORED refused: it runs on the GDN window log "
            "(VLLM_TPU_GDN_WINDOW_LOG=1)"
        )


def validate_gdn_window_log(cfg) -> None:
    """Validate VLLM_TPU_GDN_WINDOW_LOG constraints (MTP decode without megakernel)."""
    from vllm_torchtpu import (  # experimental-env-read: deployment config
        envs as shared_envs,  # experimental-env-read: shared Raiden pool tags
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        is_megakernel_requested,
    )

    transfer = pd_transfer_config(cfg)
    reasons = []
    if num_speculative_tokens(cfg) < 1:
        reasons.append("it logs MTP draft positions and needs a speculative config")
    if (
        transfer is not None
        and (
            transfer.kv_role != "kv_consumer"
            or not shared_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER  # experimental-env-read: shared Raiden pool tags  # noqa: E501
            or cfg.parallel_config.tensor_parallel_size <= 1
        )
    ):
        reasons.append(
            "of a PD pair it runs only on the staged decode (a TP>1 kv_consumer "
            "with TPU_RAIDEN_POOL_TAGS_PER_LAYER=1)"
        )
    if is_megakernel_requested(
        shared_envs.VLLM_TPU_MEGAKERNEL, getattr(cfg, "additional_config", None)
    ):
        reasons.append(
            "the megakernel reads read offsets as checkpoint indices and writes "
            "full checkpoints"
        )
    p = cfg.parallel_config
    if p.data_parallel_size > 1:
        reasons.append(f"data parallel size {p.data_parallel_size} > 1")
    if int(getattr(p, "prefill_context_parallel_size", 1) or 1) > 1:
        reasons.append(
            f"prefill context parallel size {p.prefill_context_parallel_size} > 1"
        )
    if host_offload_enabled(cfg):
        reasons.append("host offload moves GDN checkpoint pages")
    c = cfg.cache_config
    if c.enable_prefix_caching and c.prefix_cache_retention_interval != 0:
        reasons.append(
            "prefix caching with "
            f"prefix_cache_retention_interval={c.prefix_cache_retention_interval!r} "
            "retains decode-filled GDN boundary states that the window log does "
            "not write as checkpoints (set --prefix-cache-retention-interval=0 "
            "or disable prefix caching)"
        )
    if reasons:
        raise ValueError("VLLM_TPU_GDN_WINDOW_LOG refused: " + "; ".join(reasons))


_register_non_prefix_cacheable_types()
