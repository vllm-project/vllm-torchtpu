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
"""Host-DRAM prefix-cache offload geometry for the Qwen4Exp unified pool.

The unified pool is one raw tensor of ``num_blocks`` uniform pages. Every
cache group -- QSA main KV (FP8 head-packed, one layer or a layer pair per
page), compressed keys (BF16, one layer per page or several packed), the
raw rings, and the GDN/PLE align checkpoints -- owns whole pages of it,
addressed by scheduler block ID. A
(group, block) offload key therefore names exactly one page, and moving that
page as opaque bytes restores the group's data bit for bit, whatever its
dtype or logical shape: there is no per-group geometry to agree on.

The pool is born as the carrier attention cache: the first attention group's
spec, with its manager block as the kernel block, laid out by
``Qwen4ExpPooledQSABackend`` (see ``kv_cache_materializer``'s
``_pool_attention_geometry`` and ``Qwen4ExpPooledCache.kernel_block_sizes``).
Raiden registers the pool with that same typed shape, so one Raiden row is
one manager page and every transfer is a whole-page DMA.

Under the gcd group-size rule (the TPU default) a group holds several layers
and a worker backs one pool region per layer slot it owns: one raw tensor of
``num_blocks`` pages each (two on a served PP8 TP1 stage). Block ``b`` of a
group is then row ``b`` of each region, so the connector registers every
region and a key moves that row of each; the bytes of every layer of the
group still round-trip whole. A pipeline stage registers its own regions,
and a key covers the block on every stage.
"""

import math

from vllm.v1.kv_cache_interface import AttentionSpec, EncoderOnlyAttentionSpec

QWEN4_EXP_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)


def is_qwen4_exp(vllm_config) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    architecture = getattr(model_config, "architecture", None)
    return isinstance(architecture, str) and architecture in QWEN4_EXP_ARCHITECTURES


def _carrier_spec(kv_cache_config) -> AttentionSpec:
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, AttentionSpec) and not isinstance(
            spec, EncoderOnlyAttentionSpec
        ):
            return spec
    raise ValueError("Qwen4Exp unified pool has no attention carrier group")


def offload_pool_geometry(vllm_config, kv_cache_config):
    """Raiden row geometry of the pool for ``resolve_kernel_geometry``.

    Returns ``(kernel_block_size, per_block_shape, kv_dtype,
    device_block_size)`` with one kernel row per manager page.
    """
    import torch

    from .attention import Qwen4ExpPooledQSABackend

    groups = kv_cache_config.kv_cache_groups
    pages = {group.kv_cache_spec.page_size_bytes for group in groups}
    if len(pages) != 1:
        raise ValueError(
            f"Qwen4Exp host offload needs one uniform pool page, got {sorted(pages)}"
        )
    (page_bytes,) = pages
    tensors = getattr(kv_cache_config, "kv_cache_tensors", None) or ()
    if len({tensor.size for tensor in tensors}) > 1:
        raise ValueError(
            "Qwen4Exp host offload needs every cache descriptor in one backing pool"
        )
    if tensors and tensors[0].size % (kv_cache_config.num_blocks * page_bytes):
        # The backing allocation is a whole number of regions of
        # num_blocks pages each (kv_cache_materializer.layer_to_pool_index).
        # Under the gcd group-size rule a block ID's layers sit in several
        # regions (one per layer slot this worker backs: 2 on a served PP8
        # stage); the connector registers every region and a key moves the
        # block's row of each, so a group's block still round-trips whole.
        raise ValueError(
            "Qwen4Exp host offload needs whole pool regions of "
            f"{kv_cache_config.num_blocks} x {page_bytes} bytes, got "
            f"{tensors[0].size} bytes"
        )
    spec = _carrier_spec(kv_cache_config)
    shape = Qwen4ExpPooledQSABackend.get_kv_cache_shape(
        num_blocks=1,
        block_size=spec.block_size,
        num_kv_heads=spec.num_kv_heads,
        head_size=spec.head_size,
        cache_dtype_str=spec.dtype,
    )
    per_block_shape = tuple(shape[1:])
    row_bytes = math.prod(per_block_shape) * torch.empty(0, dtype=spec.dtype).itemsize
    if row_bytes != page_bytes:
        raise ValueError(
            f"Qwen4Exp pool carrier rows hold {row_bytes} bytes, but pages "
            f"hold {page_bytes}"
        )
    return spec.block_size, per_block_shape, spec.dtype, spec.block_size


def pool_regions(kv_cache_config) -> int:
    """Raw pool regions behind one worker's unified pool (one per layer slot).

    The materializer allocates ``backing bytes / (num_blocks * page)`` raw
    tensors (``allocate_raw_kv_cache_tensors``); the offload connector must
    register exactly that many distinct storages, or a key would move only
    part of a block's layers.
    """
    page = max(g.kv_cache_spec.page_size_bytes for g in kv_cache_config.kv_cache_groups)
    tensors = kv_cache_config.kv_cache_tensors
    return tensors[0].size // (kv_cache_config.num_blocks * page) if tensors else 0


TIER_KINDS = ("main", "keys", "gdn", "ple")


def tier_group_kind(spec, layer_names) -> str:
    """What a cache group holds, for the host tier's size classes.

    ``main`` (QSA main KV), ``keys`` (compressed keys, ``.compressed_k``
    layers), ``gdn`` (GDN state checkpoints) or ``ple`` (PLE state
    checkpoints, ``.ple`` layers). ``layer_names`` are the group's layers
    on every worker.
    """
    from vllm.v1.kv_cache_interface import MambaSpec

    names = list(layer_names)
    if not names:
        raise ValueError(
            "Qwen4Exp host tier: a cache group with no layers on any worker"
        )
    if isinstance(spec, MambaSpec):
        suffix, kinds = ".ple", ("ple", "gdn")
    elif isinstance(spec, AttentionSpec):
        suffix, kinds = ".compressed_k", ("keys", "main")
    else:
        raise ValueError(
            f"Qwen4Exp host tier: no class for a {type(spec).__name__} group"
        )
    marked = [name.endswith(suffix) for name in names]
    if any(marked) and not all(marked):
        raise ValueError(
            f"Qwen4Exp host tier: group mixes {suffix} layers with others: {names}"
        )
    return kinds[0] if marked[0] else kinds[1]


def _compressed_key_live_bytes(vllm_config) -> int:
    from .pd_manifest import compressed_live_bytes
    from .pool_layout import pooled_cache_specs

    layout, _ = pooled_cache_specs(vllm_config)
    live = compressed_live_bytes(layout)
    if live is None:
        raise ValueError(
            "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_KEY_ROWS needs "
            "unpacked, unmerged compressed keys (one layer's keys at the start "
            "of each page)"
        )
    return live


def _merged_key_row_bytes(vllm_config) -> int | None:
    """Bytes of one block's merged compressed keys, or None when unmerged."""
    from .pool_layout import pooled_cache_specs

    layout, _ = pooled_cache_specs(vllm_config)
    if not layout.merged_compressed:
        return None
    if layout.merged_key_span != 1:
        raise ValueError(
            "TPURaidenOffloadingConnector: host tier classes take merged keys "
            f"of one page a main-KV ID, got span {layout.merged_key_span}"
        )
    return layout.page_bytes // layout.compressed_columns_per_page


def get_offload_hooks():
    """Return the offload hook bundle consumed by shared ``offload/`` modules."""
    from types import SimpleNamespace

    from .pool_layout import POOLED_GDN_CONV_STATE_DTYPE, merge_compressed_k_enabled

    return SimpleNamespace(
        is_model=is_qwen4_exp,
        offload_pool_geometry=offload_pool_geometry,
        pool_regions=pool_regions,
        tier_group_kind=tier_group_kind,
        gdn_conv_state_dtype=POOLED_GDN_CONV_STATE_DTYPE,
        merge_compressed_k_enabled=merge_compressed_k_enabled,
        compressed_key_live_bytes=_compressed_key_live_bytes,
        merged_key_row_bytes=_merged_key_row_bytes,
    )
