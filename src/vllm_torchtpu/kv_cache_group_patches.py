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
"""KV cache grouping patches for models that pack cache groups block-outer.

Both patch vLLM's `vllm.v1.core.kv_cache_planning` and are switched by
default-off shared features (`model_features`), so other models plan their
cache exactly as upstream does.
"""

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def order_pages_by_size(groups: list) -> list:
    """Place each group's pages largest first inside a block-outer block.

    Upstream packs a group's pages in registration order. Main KV and SWA pages
    are powers of two and the block stride is a multiple of the largest one, so
    largest-first puts each on a multiple of its own size, as CSA2's whole-page
    addressing needs. Indexer pages (132-byte records in 4 KiB units) are
    smaller than every main page, so they come last.
    """
    import dataclasses

    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    ordered_groups = []
    for group in groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            specs = dict(
                sorted(
                    spec.kv_cache_specs.items(),
                    key=lambda item: -item[1].page_size_bytes,
                )
            )
            group = dataclasses.replace(
                group,
                layer_names=list(specs),
                kv_cache_spec=dataclasses.replace(spec, kv_cache_specs=specs),
            )
        ordered_groups.append(group)
    return ordered_groups


def patch_packed_state_group_anchor() -> None:
    """Size packed state groups by the stride-aligned block, for models that
    turn on the shared feature `packed_state_group_anchor`.

    Backport of vllm-project/vllm#67171. Upstream caps sliding-window and other
    state groups at the block size before `block_stride_alignment` rounds it
    up, so part of every DeepSeek-V4.1 v2 SWA block stays empty and the SWA
    layers take extra groups. Builds the fixed `_get_packed_kv_cache_groups`
    from its source; a no-op once upstream has the fix, and a warning if the
    source changed without it.
    """
    import functools
    import inspect
    import textwrap

    from vllm.v1.core import kv_cache_planning

    from vllm_torchtpu import model_features

    original = kv_cache_planning._get_packed_kv_cache_groups
    if getattr(original, "_tpu_state_group_anchor_patch", False):
        return
    source = textwrap.dedent(inspect.getsource(original))
    needle = "\n    groups = []\n    for spec, page_size_layers, balanced in bucketed:"
    fix = """
    anchor_bytes = round_up(
        anchor_bytes,
        math.lcm(*(s.block_stride_alignment or 1 for s in kv_cache_spec.values())),
    )"""
    if "anchor_bytes = round_up(" in source:
        return
    if source.count(needle) != 1:
        logger.warning_once(
            "TPU patch for vllm#67171 not applied: _get_packed_kv_cache_groups "
            "changed without the fix; DeepSeek-V4.1 v2 SWA groups use fewer "
            "layers and the KV cache holds fewer tokens."
        )
        return
    namespace: dict = {}
    exec(
        compile(
            source.replace(needle, fix + needle), kv_cache_planning.__file__, "exec"
        ),
        kv_cache_planning.__dict__,
        namespace,
    )
    fixed = namespace["_get_packed_kv_cache_groups"]

    @functools.wraps(original)
    def _get_packed_kv_cache_groups(*args, **kwargs):
        if model_features.current().packed_state_group_anchor:
            return fixed(*args, **kwargs)
        return original(*args, **kwargs)

    # pyrefly: ignore[missing-attribute]
    _get_packed_kv_cache_groups._tpu_state_group_anchor_patch = True
    kv_cache_planning._get_packed_kv_cache_groups = _get_packed_kv_cache_groups
    logger.info(
        "Applied TPU patch: packed state groups sized by the stride-aligned "
        "block (shared feature packed_state_group_anchor)."
    )


def patch_kv_page_order() -> None:
    """Order pages largest first within each cache group, for models that turn
    on the shared feature `kv_pages_largest_first`.

    See `order_pages_by_size`. `get_kv_cache_configs` calls the module
    attribute, so EngineCore's layout uses the reordered groups as well.
    """
    import functools

    from vllm.v1.core import kv_cache_planning

    from vllm_torchtpu import model_features

    original = kv_cache_planning.get_kv_cache_groups
    if getattr(original, "_tpu_kv_page_order_patch", False):
        return

    @functools.wraps(original)
    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        groups = original(vllm_config, kv_cache_spec)
        if not model_features.current().kv_pages_largest_first:
            return groups
        return order_pages_by_size(groups)

    # pyrefly: ignore[missing-attribute]
    get_kv_cache_groups._tpu_kv_page_order_patch = True
    kv_cache_planning.get_kv_cache_groups = get_kv_cache_groups
    logger.info("Applied TPU patch: KV cache pages ordered largest first.")
