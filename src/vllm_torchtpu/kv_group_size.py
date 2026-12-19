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
"""KV cache group size rule (see _patch_vllm_kv_cache_group_size)."""

import importlib
from functools import wraps
from typing import Any

_KV_GROUP_SIZE_HOOKS: dict[str, Any] = {}
_AUTO_REGISTERED = False


def _ensure_registered() -> None:
    """Load model-directory KV group-size hooks without importing model code."""
    global _AUTO_REGISTERED
    if _AUTO_REGISTERED:
        return
    _AUTO_REGISTERED = True
    from vllm_torchtpu.models import MODEL_DIRECTORIES

    for name in MODEL_DIRECTORIES:
        pkg = importlib.import_module(f"vllm_torchtpu.models.{name}")
        fn = getattr(pkg, "register_kv_group_size_hook", None)
        if callable(fn):
            fn()


def register_kv_group_size_hook(
    architectures: tuple[str, ...] | list[str], target: Any
) -> None:
    """Register a lazy ``'module:attr'`` KV group-size hook for ``architectures``."""
    for arch in architectures:
        _KV_GROUP_SIZE_HOOKS[arch] = target


def _architecture_of(vllm_config: Any) -> str | None:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    arch = getattr(model_config, "architecture", None)
    return arch if isinstance(arch, str) else None


def effective_kv_cache_group_size_rule(vllm_config: Any = None) -> str:
    """Return the active KV cache group-size rule after running any model hook."""
    import vllm.v1.core.kv_cache_planning as kcp

    from vllm_torchtpu import envs

    if vllm_config is not None:
        apply_model_kv_group_size_rule(vllm_config)
    return (
        getattr(kcp, "_tpu_group_size_rule", None) or envs.TPU_KV_CACHE_GROUP_SIZE_RULE
    )


def apply_model_kv_group_size_rule(vllm_config: Any) -> None:
    """Invoke any model-registered KV group-size hook for ``vllm_config``.

    Spawned ``EngineCoreProc`` processes do not re-run
    ``VerifyAndUpdateConfig.verify_and_update_config``; calling this before KV
    cache planning ensures models with per-config group-size rules (e.g. GCD vs
    min) agree between the engine core and workers.
    """
    if vllm_config is None:
        return
    _ensure_registered()
    arch = _architecture_of(vllm_config)
    if arch is None:
        return
    target = _KV_GROUP_SIZE_HOOKS.get(arch)
    if target is None:
        return
    if isinstance(target, str):
        module, sep, attr = target.partition(":")
        if not sep or not module or not attr:
            raise ValueError(f"Expected 'module:attr' target, got {target!r}")
        fn = getattr(importlib.import_module(module), attr)
    else:
        fn = target
    res = fn(vllm_config)
    if isinstance(res, str):
        import vllm.v1.core.kv_cache_planning as kcp

        kcp.__dict__["_tpu_group_size_rule"] = res
        if res != "min":
            _install_kcp_grouper_patch(kcp, res)


def kv_cache_group_size(bucket_sizes: list[int], rule: str = "gcd") -> int:
    """Layers per KV cache group for buckets of same-type layers.

    "min" is upstream vLLM: the smallest bucket, widened to the largest when
    that is under 1.5x it. A lone layer of its own kind (Qwen3.8's PLE)
    then forces one group per layer, so every cached block takes one block
    ID per layer. "gcd" sizes groups from the buckets of more than one layer
    (their GCD) and pads the small ones up to it: Qwen3.8 gets 12 (main KV,
    compressed keys and raw rings one group each, GDN three, PLE one with 11
    padding slots), as Qwen3.5 gets 15.
    """
    import math

    if not bucket_sizes:
        raise ValueError("KV cache grouping needs at least one layer bucket")
    if rule == "min":
        size = min(bucket_sizes)
        if max(bucket_sizes) < size * 1.5:
            size = max(bucket_sizes)
        return size
    if rule != "gcd":
        raise ValueError(f"Unknown TPU_KV_CACHE_GROUP_SIZE_RULE {rule!r}")
    multi = [n for n in bucket_sizes if n > 1]
    return math.gcd(*(multi or bucket_sizes))


def kv_cache_layer_buckets(kv_cache_spec: dict) -> list[list[str]]:
    """Same-type layer buckets of a uniform-page KV cache plan, as the TPU group-size
    patch builds them (vllm_torchtpu._patch_vllm_kv_cache_group_size): layers with
    equal specs share a bucket, and a bucket absorbs another spec its first spec's
    ``merge`` accepts, except across a ``kv_cache_bucket`` boundary.

    ``kv_cache_bucket`` (an optional class or instance attribute, ``None`` by
    default): specs whose values differ never share a bucket. Models can tag
    incompatible layer specs (for example, non-prefix-cacheable draft layers
    whose ``merge`` would otherwise accept target-layer specs with equal
    fields) so they keep their own buckets instead of distorting multi-layer
    bucket GCDs."""
    from collections import defaultdict

    same_type_layers = defaultdict(list)
    for layer_name, layer_spec in kv_cache_spec.items():
        tag = getattr(layer_spec, "kv_cache_bucket", None)
        same_type_layers[(tag, layer_spec)].append(layer_name)
    layer_buckets: list[list[str]] = []
    spec_buckets: list[list] = []
    for (tag, layer_spec), layer_names in same_type_layers.items():
        for names, specs in zip(layer_buckets, spec_buckets):
            if getattr(specs[0], "kv_cache_bucket", None) != tag:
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
    return layer_buckets


# Provenance: adapted from upstream
# ``vllm/v1/core/kv_cache_planning.py::_get_kv_cache_groups_uniform_page_size``
# at pinned ``vllm@v0.34.0``. Wrapping the upstream function is not feasible
# because bucket merging and ``group_size`` selection are fused in a single
# monolithic body with no hook points for ``kv_cache_bucket`` separation or the
# ``gcd`` sizing rule. Remove/replace if upstream exposes a pluggable group
# sizing policy.
def get_kv_cache_groups_uniform_page_size(kv_cache_spec: dict, rule: str):
    """Build uniform-page KV cache groups sized by ``kv_cache_group_size``."""
    import vllm.v1.core.kv_cache_planning as kcp

    layer_buckets = kv_cache_layer_buckets(kv_cache_spec)
    group_size = kv_cache_group_size([len(b) for b in layer_buckets], rule)
    grouped_layers = []
    for layers in layer_buckets:
        # Strided split (layers[i::num_groups]) as upstream, so a pipeline
        # stage's layers spread over the groups instead of padding them.
        num_groups = kcp.cdiv(len(layers), group_size)
        for i in range(num_groups):
            grouped_layers.append(layers[i::num_groups])
    return kcp.create_kv_cache_group_specs(kv_cache_spec, grouped_layers)


def _patch_engine_core_kv_group_size() -> None:
    """Ensure ``EngineCore._initialize_kv_caches`` applies model group-size hooks."""
    from vllm.v1.engine.core import EngineCore

    orig = EngineCore._initialize_kv_caches
    if getattr(orig, "_tpu_model_kv_group_size_patch", False):
        return

    @wraps(orig)
    def _initialize_kv_caches(self, vllm_config, *args, **kwargs):
        apply_model_kv_group_size_rule(vllm_config)
        return orig(self, vllm_config, *args, **kwargs)

    _initialize_kv_caches.__dict__["_tpu_model_kv_group_size_patch"] = True
    EngineCore._initialize_kv_caches = _initialize_kv_caches


def _install_kcp_grouper_patch(kcp: Any, rule: str) -> None:
    """Install (or update) the uniform-page grouper patch on ``kcp``."""
    from vllm_torchtpu.logger import init_logger

    if (
        getattr(kcp, "_tpu_group_size_patch", False)
        and kcp.__dict__.get("_tpu_group_size_rule") == rule
    ):
        return

    def _get_kv_cache_groups_uniform_page_size(kv_cache_spec):
        return get_kv_cache_groups_uniform_page_size(kv_cache_spec, rule)

    kcp._get_kv_cache_groups_uniform_page_size = _get_kv_cache_groups_uniform_page_size
    kcp.__dict__["_tpu_group_size_patch"] = True
    kcp.__dict__["_tpu_group_size_rule"] = rule
    init_logger(__name__).info("Applied TPU patch: KV cache group size rule %s", rule)


def patch_kv_cache_group_size() -> None:
    """Size uniform-page KV cache groups by ``TPU_KV_CACHE_GROUP_SIZE_RULE``.

    Inert on ``kv_cache_planning`` when ``TPU_KV_CACHE_GROUP_SIZE_RULE`` is
    ``"min"`` (upstream default); still installs the lazy ``EngineCore`` hook
    so models with their own default group-size rule apply it before planning.
    """
    import vllm.v1.core.kv_cache_planning as kcp

    from vllm_torchtpu import envs

    _patch_engine_core_kv_group_size()

    if getattr(kcp, "_tpu_group_size_patch", False):
        return
    rule = envs.TPU_KV_CACHE_GROUP_SIZE_RULE
    if rule == "min":
        return

    _install_kcp_grouper_patch(kcp, rule)
