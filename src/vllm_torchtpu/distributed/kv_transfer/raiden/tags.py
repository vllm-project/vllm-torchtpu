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
"""Pool-tag vocabulary shared with the Raiden controller.

These strings are wire-visible: they name pools in manifests and byte-span
registrations on both sides of a disagg pair, and the live-pair acceptance
gate builds its expected tag list from them. The values are frozen; changing
one is a coupled two-repo protocol change, not a refactor.
"""

from collections.abc import Callable

TAG_FA = "fa"
TAG_GDN_CONV = "gdn.conv"
TAG_GDN_SSM = "gdn.ssm"
TAG_DSA_IDX = "dsa.idx"
TAG_MLA_NOPE = "mla.nope"
TAG_MLA_ROPE = "mla.rope"

# DeepSeek-V4. Its logical caches alias one array at the same byte offset and
# are told apart only by block ID, so every tag carries a ``.g{index}`` suffix
# naming its kv-cache group. Without it a tag would address another cache's
# pages.
TAG_DSV4_CSA_NOPE = "dsv4.csa.nope"
TAG_DSV4_CSA_ROPE = "dsv4.csa.rope"
TAG_DSV4_IDX = "dsv4.idx"
TAG_DSV4_HCA = "dsv4.hca"
TAG_DSV4_SWA = "dsv4.swa"
# The compressor's paged staging buffer. One tag per compressed-KV role,
# because their windows, and so their per-request block counts, differ.
TAG_DSV4_STATE_CSA = "dsv4.state.csa"
TAG_DSV4_STATE_IDX = "dsv4.state.idx"
TAG_DSV4_STATE_HCA = "dsv4.state.hca"


# MiniMax-M3 (MSA). Every pool ships whole pages to the same-index rank of
# an identical TP/DCP destination, so each pool carries a ``.l<ordinal>``
# suffix (see ``layer_tag``): the K/V page, the indexer page (scale row
# folded in), the shared per-layer-group scale page (owner layers only) and
# the DSpark draft attention cache.
TAG_MSA_KV = "msa.kv"
TAG_MSA_IDX = "msa.idx"
TAG_MSA_SCALE = "msa.scale"
TAG_DSPARK_FA = "dspark.fa"
MINIMAX_CLASS_TAGS = (TAG_MSA_KV, TAG_MSA_IDX, TAG_MSA_SCALE, TAG_DSPARK_FA)


def dsv4_group_tag(base_tag: str, group_index: int) -> str:
    """``dsv4.swa`` + group 3 -> ``dsv4.swa.g3``."""
    return f"{base_tag}.g{int(group_index)}"


# Per-layer tags: ``<class tag>.l<layer index>``. A pipeline-parallel
# producer stage registers only its own layers, so pools pair up by layer
# rather than by manifest position; both transfer peers must build their
# manifests with the same policy.
_LAYER_SUFFIX = ".l"


def layer_tag(tag: str, layer_index: int) -> str:
    """Tag of one layer's pool under the per-layer tagging policy."""
    if layer_index < 0:
        raise ValueError(f"layer index must be non-negative: {layer_index}")
    return f"{tag}{_LAYER_SUFFIX}{layer_index}"


def split_layer_tag(tag: str) -> tuple[str, int | None]:
    """(class tag, layer index) of a tag; the index is None when absent."""
    head, sep, tail = tag.rpartition(_LAYER_SUFFIX)
    if sep and tail.isdigit():
        return head, int(tail)
    return tag, None


def class_tag(tag: str) -> str:
    """The tag with any per-layer suffix removed."""
    return split_layer_tag(tag)[0]


def libtpu_key(package_version: Callable[[str], str] | None) -> str:
    """libtpu identity for a layout fingerprint.

    An injected ``package_version`` (tests) is used as given; otherwise the
    build actually loaded, which may come from ``TPU_LIBRARY_PATH`` rather than
    the pip package (see ``tpu_info.get_libtpu_cache_key``).
    """
    if package_version is not None:
        return package_version("libtpu")
    # Deferred so that importing this module does not import tpu_info.
    from vllm_torchtpu.tpu_info import get_libtpu_cache_key

    return get_libtpu_cache_key()
