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
"""Uniform-page KV cache group sizing rule and TPU KVCacheConfigBuilder."""

import math
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import vllm.v1.core.kv_cache_planning as kcp
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    HiddenStateCacheSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
)

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def kv_cache_group_size(bucket_sizes: list[int], rule: str = "gcd") -> int:
    """Return layers per KV cache group under ``"min"`` (upstream) or ``"gcd"``.

    ``"gcd"`` takes the GCD of multi-layer buckets (falling back to all buckets
    when none exceed 1) and pads smaller buckets up to it.
    """
    if not bucket_sizes:
        raise ValueError("KV cache grouping needs at least one layer bucket")
    if rule == "min":
        size = min(bucket_sizes)
        if max(bucket_sizes) < size * 1.5:
            size = max(bucket_sizes)
        return size
    if rule != "gcd":
        raise ValueError(f"Unknown kv_cache_group_size_rule {rule!r}")
    multi = [n for n in bucket_sizes if n > 1]
    return math.gcd(*(multi or bucket_sizes))


def kv_cache_layer_buckets(kv_cache_spec: dict[str, Any]) -> list[list[str]]:
    """Group layers into same-type buckets matching vLLM's uniform-page merger.

    Layers with equal specs share a bucket, and compatible specs are merged via
    their first spec's ``merge`` method.
    """
    same_type_layers: dict[Any, list[str]] = defaultdict(list)
    for layer_name, layer_spec in kv_cache_spec.items():
        same_type_layers[layer_spec].append(layer_name)
    layer_buckets: list[list[str]] = []
    spec_buckets: list[list[Any]] = []
    for layer_spec, layer_names in same_type_layers.items():
        for names, specs in zip(layer_buckets, spec_buckets):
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
    return layer_buckets


def get_kv_cache_groups_uniform_page_size(
    kv_cache_spec: dict[str, KVCacheSpec], rule: str
) -> list[KVCacheGroupSpec]:
    """Build uniform-page KV cache groups sized by ``kv_cache_group_size``.

    Copied from ``vllm/v1/core/kv_cache_planning.py``
    (``_get_kv_cache_groups_uniform_page_size``, pinned ``vllm==v0.34.0``)
    because upstream hardcodes the ``min`` group-size rule without a
    configurable hook, so the group-sizing step cannot be wrapped cleanly.
    """
    layer_buckets = kv_cache_layer_buckets(kv_cache_spec)
    group_size = kv_cache_group_size([len(b) for b in layer_buckets], rule)
    grouped_layers = []
    for layers in layer_buckets:
        num_padding_layers = group_size - len(layers) % group_size
        if num_padding_layers != group_size:
            logger.warning(
                "Add %d padding layers, may waste at most %.2f%% KV cache memory",
                num_padding_layers,
                num_padding_layers / len(layers) * 100,
            )
        # Strided split (layers[i::num_groups]) as upstream, so a pipeline
        # stage's layers spread over the groups instead of padding them.
        num_groups = kcp.cdiv(len(layers), group_size)
        for i in range(num_groups):
            grouped_layers.append(layers[i::num_groups])
    return kcp.create_kv_cache_group_specs(kv_cache_spec, grouped_layers)


class TpuKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """KVCacheConfigBuilder that applies ``SharedFeatures.kv_cache_group_size_rule``.

    TODO(https://github.com/vllm-project/vllm/issues/54106): Remove this builder
    and ``TpuPlatform.get_kv_cache_config_builder_cls`` once upstream vLLM
    supports configurable GCD uniform-page KV cache group sizing.
    """

    def get_kv_cache_groups(
        self,
        vllm_config: "VllmConfig",
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        # Adapted from `DefaultKVCacheConfigBuilder.get_kv_cache_groups` in
        # `vllm/v1/core/kv_cache_planning.py` (pinned `vllm==v0.34.0`). Upstream
        # does not expose a hook to swap only the uniform-page grouping step
        # before `HiddenStateCacheSpec` page alignment, so we copy this dispatch
        # path and call upstream's private helpers (`_get_packed_kv_cache_groups`,
        # `_ensure_min_page_size`, `_largest_divisor_at_most`) directly.
        rule = model_features.current().kv_cache_group_size_rule
        if vllm_config.model_config.supports_kv_cache_grouping or rule != "gcd":
            return super().get_kv_cache_groups(vllm_config, kv_cache_spec)

        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            kcp.unify_hybrid_kv_cache_specs(kv_cache_spec)

        if kcp.is_kv_cache_type_attention_free(kv_cache_spec):
            return []

        if hisparse_groups := kcp.get_hisparse_kv_cache_groups(
            vllm_config, kv_cache_spec
        ):
            return hisparse_groups

        if kcp.is_kv_cache_spec_uniform(
            kv_cache_spec
        ) or kcp.UniformTypeKVCacheSpecs.from_specs(kv_cache_spec):
            return super().get_kv_cache_groups(vllm_config, kv_cache_spec)

        hidden_specs = {
            k: v
            for k, v in kv_cache_spec.items()
            if isinstance(v, HiddenStateCacheSpec)
        }
        filtered_spec = {
            k: v
            for k, v in kv_cache_spec.items()
            if not isinstance(v, HiddenStateCacheSpec)
        }

        if kcp._get_packed_kv_cache_groups(vllm_config, filtered_spec):
            return super().get_kv_cache_groups(vllm_config, kv_cache_spec)

        try:
            filtered_spec = kcp.unify_kv_cache_spec_page_size(filtered_spec)
        except NotImplementedError:
            return super().get_kv_cache_groups(vllm_config, kv_cache_spec)

        groups = get_kv_cache_groups_uniform_page_size(filtered_spec, rule)

        if hidden_specs:
            common_page = kcp.get_uniform_page_size([g.kv_cache_spec for g in groups])
            groups, common_page = kcp._ensure_min_page_size(
                groups, common_page, hidden_specs
            )
            group_block_size = math.gcd(*(g.kv_cache_spec.block_size for g in groups))
            for name, spec in hidden_specs.items():
                per_token = (
                    spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
                )
                max_block_size = max(common_page // per_token, 1)
                new_bs = kcp._largest_divisor_at_most(group_block_size, max_block_size)
                wasted_bytes = common_page - new_bs * per_token
                logger.info(
                    "Using block size %d for hidden-state cache layer %s; "
                    "page alignment wastes %d bytes (%.2f%%) per block",
                    new_bs,
                    name,
                    wasted_bytes,
                    wasted_bytes / common_page * 100,
                )
                aligned = replace(spec, block_size=new_bs, page_size_padded=common_page)
                groups.append(KVCacheGroupSpec([name], aligned))

        return groups
