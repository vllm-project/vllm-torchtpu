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

# MiniMax M3. Heterogeneous private typed KV cache classes under one unified
# block table (plus a single packed-staging pool when packed Stage-3 is on).
MM3_TAG_PREFIX = "mm3."
TAG_MM3_KV = "mm3.kv"
TAG_MM3_IDX = "mm3.idx"
TAG_MM3_SCALE = "mm3.scale"
TAG_MM3_DRAFT = "mm3.draft"
TAG_MM3_PACKED = "mm3.packed"
# The whole-row packed tag of the last pipeline stage (the one holding the
# DSpark draft KV) under kv_connector_extra_config pp_packed_draft_tag: its
# row (its own layers plus the draft pages) no longer sets the row every
# other stage registers under ``mm3.packed``.
TAG_MM3_PACKED_DRAFT = "mm3.packed.draft"
# stage3_draft_packed (`raiden.draft_packed`): one pool per peer holding a
# page of every DSpark draft layer, laid out [piece][layer] so a request-owned
# draft chunk of all layers is one span. Not a `mm3.packed` (staging) tag.
TAG_MM3_DRAFT_PACKED = "mm3.draftpk"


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


# Request-owned DSpark draft slabs: ``<draft tag>.o<owner>``. A request-owned
# (kv_rank_partitions) decode registers each draft pool once per owner rank
# over that owner's contiguous block slab, and its producer aliases its draft
# pool under the same tags; a load pulls only its owner's tag
# (`pool_manifest.request_owned_draft_slabs`). The suffix is not part of the
# class tag or the layer index.
_OWNER_SUFFIX = ".o"


def owner_draft_tag(tag: str, owner: int) -> str:
    """``mm3.draft.l57`` + owner 3 -> ``mm3.draft.l57.o3``."""
    if owner < 0:
        raise ValueError(f"owner must be non-negative: {owner}")
    if not tag.startswith(TAG_MM3_DRAFT) or draft_tag_owner(tag)[1] is not None:
        raise ValueError(f"not a MiniMax M3 draft tag without owner: {tag!r}")
    return f"{tag}{_OWNER_SUFFIX}{int(owner)}"


def draft_tag_owner(tag: str) -> tuple[str, int | None]:
    """(tag without owner suffix, owner) of a draft slab tag; the owner is
    None for any other tag. A shadow slot suffix (`shadow_slot_tag`) is
    dropped too."""
    tag = shadow_tag_slot(tag)[0]
    if tag.startswith(TAG_MM3_DRAFT):
        head, sep, tail = tag.rpartition(_OWNER_SUFFIX)
        if sep and tail.isdigit():
            return head, int(tail)
    return tag, None


# Request-owned shadow copy-out (kv_connector_extra_config owned_shadow_slots,
# `raiden.owned_shadow`): a producer copies each owned chunk's pages from the
# live KV pools into one of S shadow slot buffers and registers that slot's
# pools under ``<tag>.sh<slot>`` (slot 0 keeps the plain tag); the decode
# aliases each of its pools under every slot's tags. The suffix is not part
# of the class tag, the layer index or the draft owner.
_SHADOW_SUFFIX = ".sh"
OWNED_SHADOW_MAX_SLOTS = 64


def shadow_slot_tag(tag: str, slot: int) -> str:
    """``mm3.kv.l12`` in shadow slot 2 -> ``mm3.kv.l12.sh2``; slot 0 keeps it."""
    if not 0 <= slot < OWNED_SHADOW_MAX_SLOTS:
        raise ValueError(f"owned shadow slot out of range: {slot}")
    if shadow_tag_slot(tag)[1] != 0 or tag.startswith(TAG_MM3_PACKED):
        raise ValueError(f"not a plain pool tag: {tag!r}")
    if slot == 0:
        return tag
    return f"{tag}{_SHADOW_SUFFIX}{int(slot)}"


def shadow_tag_slot(tag: str) -> tuple[str, int]:
    """(plain tag, shadow slot) of a tag; slot 0 for a tag without the
    ``.sh<slot>`` suffix."""
    head, sep, tail = tag.rpartition(_SHADOW_SUFFIX)
    if sep and head and tail.isdigit():
        return head, int(tail)
    return tag, 0


# Request-owned decode with a DSpark draft moves each request in two
# transfers, because the controller requires every tag of one transfer to
# cover every destination unit with the same extents: the target caches go to
# the owner's unit only, the owner's draft slab tags to every unit. The
# controller lets one transfer claim a producer registration, so the producer
# registers each part under its own request ID and uuid (as pull chunks do,
# `chunk_plan.chunk_req_id`); the base request ID is not registered.
OWNED_TARGET_PART = "t"
OWNED_DRAFT_PART = "d"
_OWNED_DRAFT_UUID_BIT = 1 << 62


def owned_part_req_id(req_id: str, part: str) -> str:
    """``req`` + ``"d"`` -> ``req.own-d``: the producer registration ID of
    one part of a request-owned transfer."""
    if part not in (OWNED_TARGET_PART, OWNED_DRAFT_PART):
        raise ValueError(f"unknown request-owned transfer part {part!r}")
    return f"{req_id}.own-{part}"


def owned_part_uuid(uuid: int, part: str) -> int:
    """The target part keeps the request's uuid; the draft part flips bit 62
    (uuids are positive int63)."""
    uuid = int(uuid)
    if not 0 < uuid < (1 << 63):
        raise ValueError(f"uuid must be a positive int63: {uuid}")
    if part == OWNED_TARGET_PART:
        return uuid
    if part != OWNED_DRAFT_PART:
        raise ValueError(f"unknown request-owned transfer part {part!r}")
    flipped = uuid ^ _OWNED_DRAFT_UUID_BIT
    return flipped if flipped > 0 else _OWNED_DRAFT_UUID_BIT - 1


def is_draft_tag(tag: str) -> bool:
    """Whether a (per-layer, per-owner) tag names a MiniMax M3 draft pool,
    the packed draft pool (`TAG_MM3_DRAFT_PACKED`) included."""
    return split_layer_tag(tag)[0] in (TAG_MM3_DRAFT, TAG_MM3_DRAFT_PACKED)


def split_layer_tag(tag: str) -> tuple[str, int | None]:
    """(class tag, layer index) of a tag; the index is None when absent."""
    tag = draft_tag_owner(shadow_tag_slot(tag)[0])[0]
    head, sep, tail = tag.rpartition(_LAYER_SUFFIX)
    if sep and tail.isdigit():
        return head, int(tail)
    return tag, None


def class_tag(tag: str) -> str:
    """The tag with any per-layer suffix removed."""
    return split_layer_tag(tag)[0]


# A MiniMax M3 pipeline producer's stages pack different layer sets, so
# their packed staging rows differ in size, while Raiden requires one pool
# geometry per tag across a unit's source ranks, and byte spans under a tag
# that cover every live byte of its destination block. Under per-layer pool
# tags both peers therefore register their packed staging buffer once per
# layer: aliases of one storage whose live regions are that layer's pages in
# the row. One stage owns each layer tag. The ``.p`` suffix keeps the tags
# apart under `class_tag` (their live bytes differ).
_PACKED_LAYER_SUFFIX = ".p"


def packed_layer_tag(layer_index: int) -> str:
    """``mm3.packed`` tag of one layer's pages in a per-layer packed row."""
    if layer_index < 0:
        raise ValueError(f"layer index must be non-negative: {layer_index}")
    return f"{TAG_MM3_PACKED}{_PACKED_LAYER_SUFFIX}{layer_index}"


# A pipeline producer may pack its sends into several staging buffers
# (slots, MiniMax M3 plan knob pp_packed_staging_slots). Slot 0 keeps the
# per-layer tags; slot s > 0 registers ``mm3.packed.s<s>.p<layer>`` (or
# ``mm3.packed.s<s>`` under one whole-row tag) over its own buffer, and the
# destination aliases every slot's tags over its one staging buffer.
_PACKED_SLOT_PREFIX = f"{TAG_MM3_PACKED}.s"
PACKED_STAGING_MAX_SLOTS = 4


def packed_slot_tag(tag: str, slot: int) -> str:
    """``mm3.packed.p3`` in slot 2 -> ``mm3.packed.s2.p3``; slot 0 keeps it."""
    if not 0 <= slot < PACKED_STAGING_MAX_SLOTS:
        raise ValueError(f"packed staging slot out of range: {slot}")
    if packed_tag_slot(tag) != 0 or not tag.startswith(TAG_MM3_PACKED):
        raise ValueError(f"not a slot-0 packed tag: {tag!r}")
    if slot == 0:
        return tag
    return f"{_PACKED_SLOT_PREFIX}{slot}{tag[len(TAG_MM3_PACKED):]}"


def packed_tag_slot(tag: str) -> int:
    """The packed staging slot a tag names (``mm3.packed.s2.p3``, or the
    whole-row ``mm3.packed.s2``); 0 for every other tag."""
    if not tag.startswith(_PACKED_SLOT_PREFIX):
        return 0
    digits, _, _ = tag[len(_PACKED_SLOT_PREFIX):].partition(".")
    return int(digits) if digits.isdigit() else 0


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
