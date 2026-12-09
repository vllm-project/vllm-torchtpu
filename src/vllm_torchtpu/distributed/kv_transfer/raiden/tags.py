# SPDX-License-Identifier: Apache-2.0
"""Pool-tag vocabulary shared with the Raiden controller.

These strings are wire-visible: they name pools in manifests and byte-span
registrations on both sides of a disagg pair, and the live-pair acceptance
gate builds its expected tag list from them. The values are frozen; changing
one is a coupled two-repo protocol change, not a refactor.
"""

from collections.abc import Sequence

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


# Per-stage tags: ``<class tag>.s<stage>``. TPU_RAIDEN_POOL_TAGS_PER_STAGE
# groups a pipeline producer's per-layer tags by stage: one tag per class and
# stage, owned by that stage alone and holding its layers' pools in layer
# order. Within a tag pools pair by position, as under the class tags, so both
# transfer peers must group by the same stage partition.
_STAGE_SUFFIX = ".s"


def stage_tag(tag: str, stage: int) -> str:
    """Tag of one pipeline stage's pools of a class under per-stage tags."""
    if stage < 0:
        raise ValueError(f"stage index must be non-negative: {stage}")
    return f"{tag}{_STAGE_SUFFIX}{stage}"


def split_stage_tag(tag: str) -> tuple[str, int | None]:
    """(class tag, stage index) of a tag; the index is None when absent."""
    head, sep, tail = tag.rpartition(_STAGE_SUFFIX)
    if sep and tail.isdigit():
        return head, int(tail)
    return tag, None


def class_tag(tag: str) -> str:
    """The tag with any per-layer or per-stage suffix removed."""
    head, layer = split_layer_tag(tag)
    if layer is not None:
        return head
    return split_stage_tag(tag)[0]


def parse_stage_layer_counts(text: str) -> tuple[int, ...]:
    """``"9,10,9"`` -> (9, 10, 9): the layer count of each pipeline stage, in
    stage order (vLLM's ``VLLM_PP_LAYER_PARTITION`` format)."""
    try:
        counts = tuple(int(part) for part in str(text).split(","))
    except ValueError as err:
        raise ValueError(
            f"stage layer counts must be comma-separated integers, got {text!r}"
        ) from err
    if any(count <= 0 for count in counts):
        raise ValueError(f"stage layer counts must be positive, got {text!r}")
    return counts


def stage_of_layer(stage_layer_counts: Sequence[int], layer_index: int) -> int:
    """The pipeline stage holding ``layer_index``.

    Stage s holds the ``stage_layer_counts[s]`` layers that follow the earlier
    stages' layers. A layer whose index is at or past the counts' sum (an MTP
    draft layer, numbered after the target's) belongs to the last stage, which
    runs the draft.
    """
    if layer_index < 0:
        raise ValueError(f"layer index must be non-negative: {layer_index}")
    if not stage_layer_counts:
        raise ValueError("stage layer counts must name at least one stage")
    end = 0
    for stage, count in enumerate(stage_layer_counts):
        end += int(count)
        if layer_index < end:
            return stage
    return len(stage_layer_counts) - 1
