# SPDX-License-Identifier: Apache-2.0
"""GLM per-stage pool tags (TPU_RAIDEN_POOL_TAGS_PER_STAGE).

Under per-layer tags a PP8 GLM-5.2 producer and its DCP decode name 180
transfer tags (79 mla.nope + 79 mla.rope + 22 dsa.idx, the MTP draft layer
included). Per-stage tags group them by producer stage: 24 tags for the
8-stage split, each owned by one stage, its pools paired by position. These
tests pin that without a stage partition every tag, manifest and fingerprint
stays as before, that both legs list the same layers in every tag, and that
a leg pair whose tags hold different layers (another partition, another
draft or indexer layer set, or no stage tags) is refused. The tag table and
the fingerprints are literals, so a change on either leg shows up here. No TPU
runtime or transport is involved.
"""

import contextlib
import dataclasses
import functools
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
    TPURaidenConnectorWorker,
    _Stage3LoadMeta,
)

from .raiden_test_utils import FakeTensor
from .test_glm_dcp_spans import _decode_tag_skips, _replay
from .test_glm_pp_dcp_sal import (
    _CACHED,
    RECORD_BYTES,
    SAL_PAGE_BYTES,
    _native_decode_caches,
    _producer_cache,
)
from .test_raiden_layout_fingerprint import _glm_layout_getter, _glm_versions
from .test_tpu_connector import (
    _FakeAdmissionRaidenEngine,
    _FakeRaidenControllerFacade,
    _flush_stage3_submits,
    _make_raiden_worker,
)

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"

PAGE = 256
PP = 8
DCP = 8
# SEQ_ALONG_LANE indexer page: head_dim // 4 key rows plus one scale row.
SAL_ROWS = 33
# vLLM's default split (get_pp_indices) of GLM-5.2's 78 target layers over
# 8 stages; the MTP draft layer 78 rides on the last stage.
GLM_PP8 = (9, 10, 10, 10, 10, 10, 10, 9)
NUM_LAYERS = 79
CLASSES = ("mla.nope", "mla.rope", "dsa.idx")
# A pipeline TP1 stage feeding a DCP decode at interleave == block size
# admits the SEQ_ALONG_LANE indexer page.
STAGE_SAL = True

# GLM-5.2's config.json facts the indexer and draft layers follow. vLLM's
# IndexCache rule (deepseek_v2.py) gives layer l an indexer iff
# max(l - index_skip_topk_offset + 1, 0) % index_topk_freq == 0 (no
# index_topk_pattern), and every MTP draft layer one.
GLM52_CONFIG = {
    "num_hidden_layers": 78,
    "num_nextn_predict_layers": 1,
    "index_topk": 2048,
    "index_topk_freq": 4,
    "index_skip_topk_offset": 3,
}
GLM52_INDEXER_LAYERS = (0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50)
GLM52_INDEXER_LAYERS += (54, 58, 62, 66, 70, 74, 78)

# Every stage tag's layers for the default split with the MTP draft layer, in
# pairing order: the table both legs declare in the layout fingerprint.
GLM_PP8_TAG_LAYERS = {
    "mla.nope.s0": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    "mla.rope.s0": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    "dsa.idx.s0": (0, 1, 2, 6),
    "mla.nope.s1": (9, 10, 11, 12, 13, 14, 15, 16, 17, 18),
    "mla.rope.s1": (9, 10, 11, 12, 13, 14, 15, 16, 17, 18),
    "dsa.idx.s1": (10, 14, 18),
    "mla.nope.s2": (19, 20, 21, 22, 23, 24, 25, 26, 27, 28),
    "mla.rope.s2": (19, 20, 21, 22, 23, 24, 25, 26, 27, 28),
    "dsa.idx.s2": (22, 26),
    "mla.nope.s3": (29, 30, 31, 32, 33, 34, 35, 36, 37, 38),
    "mla.rope.s3": (29, 30, 31, 32, 33, 34, 35, 36, 37, 38),
    "dsa.idx.s3": (30, 34, 38),
    "mla.nope.s4": (39, 40, 41, 42, 43, 44, 45, 46, 47, 48),
    "mla.rope.s4": (39, 40, 41, 42, 43, 44, 45, 46, 47, 48),
    "dsa.idx.s4": (42, 46),
    "mla.nope.s5": (49, 50, 51, 52, 53, 54, 55, 56, 57, 58),
    "mla.rope.s5": (49, 50, 51, 52, 53, 54, 55, 56, 57, 58),
    "dsa.idx.s5": (50, 54, 58),
    "mla.nope.s6": (59, 60, 61, 62, 63, 64, 65, 66, 67, 68),
    "mla.rope.s6": (59, 60, 61, 62, 63, 64, 65, 66, 67, 68),
    "dsa.idx.s6": (62, 66),
    "mla.nope.s7": (69, 70, 71, 72, 73, 74, 75, 76, 77, 78),
    "mla.rope.s7": (69, 70, 71, 72, 73, 74, 75, 76, 77, 78),
    "dsa.idx.s7": (70, 74, 78),
}

# The fingerprints of the caches below with the wheel versions a GLM-5.2 P/D
# run's legs report: interleaved rope.
RUN_WHEELS = {
    "torch_tpu": "0.1.1+release.2026.9.22.20261003154636",
    "libtpu": "0.0.47",
}
BOOT_INTERLEAVED = "668dd54c7291fe15856408760d4ba18e0dcf8949bdbfe0367c03dbd6fa1e9736"
# The same caches with the test stand-in versions (test_glm_pp_dcp_sal.py).
TEST_SAL = "9bba6ae18fb56361c1008457a9f538e4b6ba3e87fa31f040eac7d0ca30eb4a00"
# The same payloads plus "pool_tag_layers": GLM_PP8_TAG_LAYERS (as lists).
# Computed with plain Python: sha256
# over json.dumps(payload, sort_keys=True, separators=(",", ":"),
# ensure_ascii=True).
STAGE_TAG_GOLDEN = {
    ("test", "sal"): "fec256ae41ca1e91b0426c36f3125bf0f826a565ae56a9cfa9ef976f488dba7c",
    ("test", "has"): "d380f0a50cbe93d42c88058edd73e9a50dca735b309bc5f6a109ba2a72db2621",
    ("run", "interleaved"): (
        "6de6c40efb06ea1e827207560ea71dd34d786c7da4071768d460c2ce0b521a74"
    ),
}
# Another 78-layer partition over 8 stages.
OTHER_PP8 = (10, 10, 10, 10, 10, 10, 9, 9)
# Test versions, SEQ_ALONG_LANE, the table of: another partition, no draft
# layer, index_skip_topk_offset 2 (indexer layers 0, 1, 5, 9, ...).
OTHER_TABLE_GOLDEN = {
    "other_partition": (
        "1126cc841d0755d75519f4a94d581271441dead60865b9e6be5e6aee39baf4f4"
    ),
    "no_draft": "1c9cb5d781741aaa791343caa7eee09b9455d6ecfe9767df0b3f2b621255b03a",
    "offset_2": "5e4a7a3fe410ac9dccf5147819632dd0b21983b17727f59b7ed91df91eef168a",
}


def _run_wheels(package):
    return RUN_WHEELS[package]


def _indexer_rule(offset=3):
    """vLLM's IndexCache rule at freq 4: a target layer builds an indexer iff
    max(layer - offset + 1, 0) % 4 == 0; the MTP draft layer (78) always."""

    def has_indexer(layer):
        return layer >= 78 or max(layer - offset + 1, 0) % 4 == 0

    return has_indexer


_has_indexer = _indexer_rule()


def _caches(layers, *, sal=True, spell=str, indexer=_has_indexer, rope_dtype=None):
    """The P/D recipe's caches: SparseCore word-row MLA latents (nope one
    512-byte row per token, rope eight 64-byte tokens per row) and the
    indexer page. ``spell`` writes the layer index into the layer name;
    ``rope_dtype`` maps a layer to its rope cache dtype."""
    named = {}
    for layer in layers:
        prefix = f"model.layers.{spell(layer)}.self_attn"
        dtype = (rope_dtype or {}).get(layer, "torch.uint32")
        named[f"{prefix}.mla_attn"] = (
            FakeTensor((16, PAGE, 128), 4, dtype="torch.uint32"),
            FakeTensor((16, PAGE // 8, 128), 4, dtype=dtype),
        )
        if indexer(layer):
            shape = (SAL_ROWS, 4, PAGE) if sal else (PAGE // 4, 4, 256)
            named[f"{prefix}.indexer"] = FakeTensor(
                (16, *shape), 1, dtype="torch.uint8"
            )
    return named


def _manifest(layers, *, stages=None, stage=None, sal=True, **cache_args):
    kwargs = {}
    if stages is not None:
        kwargs = {"stage_layer_counts": stages, "pipeline_stage": stage}
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=_caches(layers, sal=sal, **cache_args),
        raw_tensors=(),
        block_size_tokens=PAGE,
        per_layer_tags=True,
        indexer_seq_along_lane=sal,
        **kwargs,
    )


def _stage_layers(stage, stages=GLM_PP8, *, draft=True):
    """The layers a pipeline stage holds: its share of the target layers, and
    on the last stage the MTP draft layer too."""
    start = sum(stages[:stage])
    end = start + stages[stage]
    if draft and stage == len(stages) - 1:
        end = NUM_LAYERS
    return range(start, end)


def _table(stages=GLM_PP8, *, draft=1, offset=3):
    """The tag table the config gives: the connector's derivation."""
    config = SimpleNamespace(**{**GLM52_CONFIG, "index_skip_topk_offset": offset})
    return rpm.glm_stage_tag_layers(
        stages,
        indexer_layers=rpm.glm_indexer_layers(
            config, num_target_layers=sum(stages), num_draft_layers=draft
        ),
        num_draft_layers=draft,
    )


def _fingerprint(manifest, *, table=None, versions=_glm_versions, sal=True):
    # The arguments _measure_raiden_glm_layout passes under per-layer tags.
    kwargs = {} if table is None else {"pool_tag_layers": table}
    return rlf.measured_glm_layout_fingerprint(
        manifest,
        page_tokens=PAGE,
        layout_getter=_glm_layout_getter,
        package_version=versions,
        hash_indexer=False,
        indexer_seq_along_lane=sal,
        **kwargs,
    )


def _pool_layers(manifest, tag):
    return [
        rpm.layer_index_from_name(pool.layer_name)
        for pool in manifest.pools
        if pool.tag == tag
    ]


# ---------------------------------------------------------------------------
# Vocabulary.
# ---------------------------------------------------------------------------


def test_stage_tags_name_a_class_and_a_stage():
    assert rtags.stage_tag("mla.nope", 3) == "mla.nope.s3"
    assert rtags.split_stage_tag("dsa.idx.s12") == ("dsa.idx", 12)
    assert rtags.split_stage_tag("mla.nope") == ("mla.nope", None)
    assert rtags.class_tag("mla.rope.s7") == "mla.rope"
    assert rtags.class_tag("mla.rope.l7") == "mla.rope"
    with pytest.raises(ValueError, match="non-negative"):
        rtags.stage_tag("mla.nope", -1)


def test_no_existing_tag_reads_as_a_stage_tag():
    # class_tag keeps every tag of the frozen vocabulary, its DSv4 / GDN group
    # forms and their per-layer forms exactly as before.
    vocabulary = [
        value
        for name, value in vars(rtags).items()
        if name.startswith("TAG_") and isinstance(value, str)
    ]
    assert len(vocabulary) == 14
    tags = list(vocabulary)
    for base in vocabulary:
        tags += [rtags.dsv4_group_tag(base, group) for group in (0, 3, 12)]
    for tag in tags:
        assert rtags.split_stage_tag(tag) == (tag, None)
        assert rtags.class_tag(tag) == tag
        assert rtags.class_tag(rtags.layer_tag(tag, 5)) == tag


def test_stage_partition_parsing_and_layer_lookup():
    assert rtags.parse_stage_layer_counts("9,10,10,10,10,10,10,9") == GLM_PP8
    assert rtags.parse_stage_layer_counts(" 9, 10 ") == (9, 10)
    for bad in ("", "9,,10", "9;10", "9,0", "-1,10", "nine"):
        with pytest.raises(ValueError, match="stage layer counts"):
            rtags.parse_stage_layer_counts(bad)
    stages = [rtags.stage_of_layer(GLM_PP8, layer) for layer in range(NUM_LAYERS)]
    expected = []
    for stage, count in enumerate(GLM_PP8):
        expected += [stage] * count
    # The MTP draft layer, numbered after the 78 target layers.
    expected.append(7)
    assert stages == expected
    assert rtags.stage_of_layer(GLM_PP8, 500) == 7
    with pytest.raises(ValueError):
        rtags.stage_of_layer(GLM_PP8, -1)


# ---------------------------------------------------------------------------
# Without a stage partition: today's per-layer tags, unchanged.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layers", [range(NUM_LAYERS), range(0, 9), range(69, 79)])
def test_without_a_partition_the_tag_set_is_the_per_layer_one(layers):
    manifest = _manifest(layers)
    expected = []
    for name in sorted(_caches(layers)):
        layer = rpm.layer_index_from_name(name)
        if name.endswith(".indexer"):
            expected.append(f"dsa.idx.l{layer}")
        else:
            expected += [f"mla.nope.l{layer}", f"mla.rope.l{layer}"]
    assert [pool.tag for pool in manifest.pools] == expected
    assert set(manifest.tag_counts().values()) == {1}


def test_the_decode_names_180_per_layer_tags_without_a_partition():
    counts = _manifest(range(NUM_LAYERS)).tag_counts()
    indexer_layers = [layer for layer in range(NUM_LAYERS) if _has_indexer(layer)]
    assert tuple(indexer_layers) == GLM52_INDEXER_LAYERS
    assert set(counts) == (
        {f"mla.nope.l{layer}" for layer in range(NUM_LAYERS)}
        | {f"mla.rope.l{layer}" for layer in range(NUM_LAYERS)}
        | {f"dsa.idx.l{layer}" for layer in indexer_layers}
    )
    assert len(counts) == 180


# ---------------------------------------------------------------------------
# With the GLM-5.2 PP8 partition: 24 tags, one owner each, paired by position.
# ---------------------------------------------------------------------------


def test_the_glm_pp8_tag_table_is_the_literal_one():
    assert len(GLM52_INDEXER_LAYERS) == 22
    config = SimpleNamespace(**GLM52_CONFIG)
    assert (
        rpm.glm_indexer_layers(config, num_target_layers=78, num_draft_layers=1)
        == GLM52_INDEXER_LAYERS
    )
    # The decode's pools, the config's derivation, and every stage's slice.
    decode = _manifest(range(NUM_LAYERS), stages=GLM_PP8)
    assert rpm.stage_tag_layers(decode) == GLM_PP8_TAG_LAYERS
    assert _table() == GLM_PP8_TAG_LAYERS
    for stage in range(PP):
        producer = _manifest(_stage_layers(stage), stages=GLM_PP8, stage=stage)
        assert rpm.stage_tag_layers(producer) == {
            tag: layers
            for tag, layers in GLM_PP8_TAG_LAYERS.items()
            if tag.endswith(f".s{stage}")
        }
    mla = [len(GLM_PP8_TAG_LAYERS[f"mla.nope.s{stage}"]) for stage in range(PP)]
    assert mla == [9, 10, 10, 10, 10, 10, 10, 10]
    indexer = [len(GLM_PP8_TAG_LAYERS[f"dsa.idx.s{stage}"]) for stage in range(PP)]
    assert indexer == [4, 3, 2, 3, 2, 3, 2, 3]
    assert GLM_PP8_TAG_LAYERS["mla.nope.s7"][-1] == 78


def _vllm_indexer_layers(config, num_layers):
    """The layers vLLM's DeepseekV2MLAAttention builds a DSA indexer for.

    Runs the pinned vLLM's own constructor for each layer on ``config``; only
    the sublayers it constructs (projections, norms, rope, the indexer and the
    MLA wrapper) are stubbed, as they need a TP group and a compile context.
    """
    from vllm.model_executor.models import deepseek_v2

    stubbed = (
        "DeepSeekV2FusedQkvAProjLinear",
        "ReplicatedLinear",
        "ColumnParallelLinear",
        "DCPGroupColumnParallelLinear",
        "RowParallelLinear",
        "RMSNorm",
        "get_rope",
        "Indexer",
        "MLAModules",
        "MultiHeadLatentAttentionWrapper",
    )
    parallel = SimpleNamespace(
        dcp_q_replicate=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    layers = []
    with contextlib.ExitStack() as stack:
        for name in stubbed:
            stack.enter_context(patch.object(deepseek_v2, name, MagicMock()))
        stack.enter_context(
            patch.object(
                deepseek_v2, "get_tensor_model_parallel_world_size", return_value=1
            )
        )
        for layer in range(num_layers):
            attn = deepseek_v2.DeepseekV2MLAAttention(
                vllm_config=SimpleNamespace(parallel_config=parallel),
                config=config,
                hidden_size=64,
                num_heads=1,
                qk_nope_head_dim=8,
                qk_rope_head_dim=8,
                v_head_dim=8,
                q_lora_rank=16,
                kv_lora_rank=16,
                cache_config=SimpleNamespace(),
                prefix=f"model.layers.{layer}.self_attn",
            )
            if attn.indexer is not None:
                layers.append(layer)
    return tuple(layers)


# (config keys, target layers, MTP draft layers, the indexer layers). The
# defaults: index_topk_freq 1, no index_topk_pattern, index_skip_topk_offset 2.
_INDEXER_RULE_CASES = {
    "no_index_topk": ({}, 4, 1, ()),
    "default_freq": ({"index_topk": 8}, 4, 0, (0, 1, 2, 3)),
    # index_topk_freq > 1 with the default offset: max(layer - 1, 0) % freq == 0.
    "freq4_default_offset": (
        {"index_topk": 8, "index_topk_freq": 4},
        12,
        1,
        (0, 1, 5, 9, 12),
    ),
    "freq3_default_offset": (
        {"index_topk": 8, "index_topk_freq": 3},
        12,
        0,
        (0, 1, 4, 7, 10),
    ),
    # An explicit offset.
    "freq4_offset0": (
        {"index_topk": 8, "index_topk_freq": 4, "index_skip_topk_offset": 0},
        12,
        1,
        (3, 7, 11, 12),
    ),
    # A pattern marks the skipping layers "S"; the offset does not apply, and
    # layers past it build one, as does every draft layer.
    "pattern": (
        {"index_topk": 8, "index_topk_pattern": "FSSF"},
        6,
        2,
        (0, 3, 4, 5, 6, 7),
    ),
    "glm52": (GLM52_CONFIG, 78, 1, GLM52_INDEXER_LAYERS),
}


@pytest.mark.parametrize("case", list(_INDEXER_RULE_CASES))
def test_the_indexer_rule_follows_vllm(case):
    keys, num_target, num_draft, expected = _INDEXER_RULE_CASES[case]
    config = SimpleNamespace(
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default"},
        **{**keys, "num_hidden_layers": num_target},
    )
    ours = rpm.glm_indexer_layers(
        config, num_target_layers=num_target, num_draft_layers=num_draft
    )
    assert ours == _vllm_indexer_layers(config, num_target + num_draft)
    assert ours == expected


def test_the_glm_pp8_split_gives_24_stage_tags():
    decode = _manifest(range(NUM_LAYERS), stages=GLM_PP8)
    counts = decode.tag_counts()
    assert len(counts) == 24
    mla = [counts[f"mla.nope.s{stage}"] for stage in range(8)]
    assert mla == [counts[f"mla.rope.s{stage}"] for stage in range(8)]
    assert mla == [9, 10, 10, 10, 10, 10, 10, 10]
    assert sum(mla) == NUM_LAYERS
    indexer = [counts[f"dsa.idx.s{stage}"] for stage in range(8)]
    assert indexer == [4, 3, 2, 3, 2, 3, 2, 3]
    assert sum(indexer) == 22
    # The same pools and per-class geometry as under per-layer tags.
    per_layer = _manifest(range(NUM_LAYERS))
    grouped_pools = sorted(
        (pool.layer_name, rtags.class_tag(pool.tag)) for pool in decode.pools
    )
    per_layer_pools = sorted(
        (pool.layer_name, rtags.class_tag(pool.tag)) for pool in per_layer.pools
    )
    assert grouped_pools == per_layer_pools
    assert decode.geometry_by_tag() == per_layer.geometry_by_tag()


def test_every_stage_owns_exactly_its_own_three_tags():
    decode_counts = _manifest(range(NUM_LAYERS), stages=GLM_PP8).tag_counts()
    owners: dict[str, int] = {}
    for stage in range(8):
        counts = _manifest(
            _stage_layers(stage), stages=GLM_PP8, stage=stage
        ).tag_counts()
        assert set(counts) == {f"{name}.s{stage}" for name in CLASSES}
        assert counts == {tag: decode_counts[tag] for tag in counts}
        for tag in counts:
            assert owners.setdefault(tag, stage) == stage
    assert set(owners) == set(decode_counts)


def test_pools_pair_by_position_inside_each_stage_tag():
    decode = _manifest(range(NUM_LAYERS), stages=GLM_PP8)
    for stage in range(8):
        producer = _manifest(_stage_layers(stage), stages=GLM_PP8, stage=stage)
        for tag in producer.tag_counts():
            src = [pool for pool in producer.pools if pool.tag == tag]
            dst = [pool for pool in decode.pools if pool.tag == tag]
            # Position k on the producer is position k on the decode: the
            # same layer and the same page geometry.
            assert [pool.layer_name for pool in src] == [
                pool.layer_name for pool in dst
            ]
            assert [
                (p.block_stride_bytes, p.live_bytes_per_block, p.regions, p.dtype_tag)
                for p in src
            ] == [
                (p.block_stride_bytes, p.live_bytes_per_block, p.regions, p.dtype_tag)
                for p in dst
            ]
            layers = _pool_layers(producer, tag)
            assert layers == sorted(layers)
    # Layer order, not name order: "model.layers.9" sorts after ".18".
    assert _pool_layers(decode, "mla.nope.s1") == list(range(9, 19))
    assert _pool_layers(decode, "dsa.idx.s7") == [70, 74, 78]


def test_pairing_depends_on_the_layer_index_only():
    # Two builds that spell the index differently (here zero-padded on the
    # decode) still pair every stage tag layer by layer, as per-layer tags do.
    decode = _manifest(range(NUM_LAYERS), stages=GLM_PP8, spell="{:02d}".format)
    for stage in (0, 1, 7):
        producer = _manifest(_stage_layers(stage), stages=GLM_PP8, stage=stage)
        for tag in producer.tag_counts():
            assert _pool_layers(producer, tag) == _pool_layers(decode, tag)


def test_a_stage_without_an_indexer_layer_gets_two_tags():
    # Layers 3-5 build no indexer, so the stage holding just them has no
    # dsa.idx tag, on its own manifest and on the decode's.
    stages = (3, 3, 72)
    decode = _manifest(range(NUM_LAYERS), stages=stages).tag_counts()
    assert set(decode) == {
        "mla.nope.s0",
        "mla.rope.s0",
        "dsa.idx.s0",
        "mla.nope.s1",
        "mla.rope.s1",
        "mla.nope.s2",
        "mla.rope.s2",
        "dsa.idx.s2",
    }
    stage = _manifest(range(3, 6), stages=stages, stage=1).tag_counts()
    assert stage == {"mla.nope.s1": 3, "mla.rope.s1": 3}
    assert "dsa.idx.s1" not in _table(stages)


@pytest.mark.parametrize(
    ("layers", "stages", "stage", "message"),
    [
        # A stage holding another stage's layers, or one layer short.
        (range(0, 9), GLM_PP8, 1, "gives it layers 9-18"),
        (range(29, 38), GLM_PP8, 3, "holds layers 29-37"),
        # The MTP draft layer on a stage that does not run the draft.
        ([*range(59, 69), 78], GLM_PP8, 6, "puts on stage 7, not on pipeline stage 6"),
        # A decode whose target layers the partition does not cover.
        (range(NUM_LAYERS), (10,) * 8, None, "this engine holds layers 0-78"),
        (range(70), GLM_PP8, None, "gives it layers 0-77"),
        (range(0, 9), GLM_PP8, 8, "outside the 8 stages"),
        (range(0, 9), (9, 0, 69), 0, "must be positive"),
    ],
)
def test_a_layer_set_the_partition_does_not_give_is_refused(
    layers, stages, stage, message
):
    with pytest.raises(rpm.ManifestError, match=message):
        _manifest(layers, stages=stages, stage=stage)


def test_stage_tags_refine_per_layer_tags():
    with pytest.raises(rpm.ManifestError, match="need per_layer_tags"):
        rpm.build_glm_mla_pool_manifest(
            named_kv_caches=_caches(range(NUM_LAYERS)),
            raw_tensors=(),
            block_size_tokens=PAGE,
            indexer_seq_along_lane=True,
            stage_layer_counts=GLM_PP8,
        )


@pytest.mark.parametrize(
    ("layers", "stage", "cache_args", "table_args"),
    [
        # The config runs the MTP draft, the decode holds no draft layer.
        (range(78), None, {}, {}),
        # A last stage holding the draft layer the config does not run.
        (range(69, 79), 7, {}, {"draft": 0}),
        # Indexer layers of index_skip_topk_offset 2 against a config of 3:
        # dsa.idx.s7 would hold 69, 73, 77, 78 instead of 70, 74, 78.
        (range(NUM_LAYERS), None, {"indexer": _indexer_rule(2)}, {}),
        (range(69, 79), 7, {"indexer": _indexer_rule(2)}, {}),
    ],
    ids=["decode_no_draft", "stage7_extra_draft", "decode_offset_2", "stage7_offset_2"],
)
def test_pools_the_config_does_not_give_a_tag_are_refused(
    layers, stage, cache_args, table_args
):
    manifest = _manifest(layers, stages=GLM_PP8, stage=stage, **cache_args)
    with pytest.raises(rpm.ManifestError, match="hold other layers than the model"):
        rpm.check_stage_tag_layers(manifest, _table(**table_args), pipeline_stage=stage)


def test_pools_the_config_gives_pass_on_every_leg():
    table = _table()
    rpm.check_stage_tag_layers(
        _manifest(range(NUM_LAYERS), stages=GLM_PP8), table, pipeline_stage=None
    )
    for stage in range(PP):
        manifest = _manifest(_stage_layers(stage), stages=GLM_PP8, stage=stage)
        rpm.check_stage_tag_layers(manifest, table, pipeline_stage=stage)
    # Without the draft on both: the last stage and the decode hold 69-77.
    no_draft = _table(draft=0)
    rpm.check_stage_tag_layers(
        _manifest(range(78), stages=GLM_PP8), no_draft, pipeline_stage=None
    )
    rpm.check_stage_tag_layers(
        _manifest(range(69, 78), stages=GLM_PP8, stage=7), no_draft, pipeline_stage=7
    )


def test_a_stage_tag_mixing_dtypes_is_refused():
    # Layer 4's rope cache in another dtype of the same itemsize: one stage
    # tag would hold two dtypes. Per-layer tags keep each in its own tag.
    rope_dtype = {4: "torch.int32"}
    with pytest.raises(rpm.ManifestError, match="mla.rope.s0 differ in dtype"):
        _manifest(range(0, 9), stages=GLM_PP8, stage=0, rope_dtype=rope_dtype)
    per_layer = _manifest(range(0, 9), rope_dtype=rope_dtype)
    assert {
        pool.dtype_tag for pool in per_layer.pools if pool.tag == "mla.rope.l4"
    } == {"int32"}


# ---------------------------------------------------------------------------
# Layout fingerprint.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "manifest",
    [
        _manifest(range(NUM_LAYERS)),
        _manifest(range(69, 79)),
        _manifest(range(NUM_LAYERS), stages=GLM_PP8),
        _manifest(range(69, 79), stages=GLM_PP8, stage=7),
    ],
    ids=["decode", "stage7", "decode_stage_tags", "stage7_stage_tags"],
)
def test_without_the_declaration_the_fingerprint_keeps_the_literals(manifest):
    # Tags never enter the hash (layouts are keyed by class), so only the
    # declaration can move it: the run values and the test literal hold.
    interleaved, payload = _fingerprint(manifest, versions=_run_wheels)
    assert interleaved == BOOT_INTERLEAVED
    assert "pool_tag_layers" not in payload
    assert _fingerprint(manifest)[0] == TEST_SAL


def test_every_leg_declares_the_tag_table_alike():
    decode = _manifest(range(NUM_LAYERS), stages=GLM_PP8)
    expected = _fingerprint(decode, table=GLM_PP8_TAG_LAYERS)
    for stage in range(8):
        producer = _manifest(_stage_layers(stage), stages=GLM_PP8, stage=stage)
        assert _fingerprint(producer, table=_table()) == expected
    fingerprint, payload = expected
    assert payload["pool_tag_layers"] == {
        tag: list(layers) for tag, layers in GLM_PP8_TAG_LAYERS.items()
    }
    assert fingerprint == STAGE_TAG_GOLDEN[("test", "sal")]
    has = _manifest(range(NUM_LAYERS), stages=GLM_PP8, sal=False)
    has_fingerprint = _fingerprint(has, table=GLM_PP8_TAG_LAYERS, sal=False)[0]
    assert has_fingerprint == STAGE_TAG_GOLDEN[("test", "has")]
    run = _fingerprint(decode, table=GLM_PP8_TAG_LAYERS, versions=_run_wheels)[0]
    assert run == STAGE_TAG_GOLDEN[("run", "interleaved")]


def test_legs_with_other_tag_tables_never_share_a_fingerprint():
    decode = _manifest(range(NUM_LAYERS), stages=GLM_PP8)
    per_layer = _fingerprint(_manifest(range(NUM_LAYERS)))[0]
    grouped = _fingerprint(decode, table=_table())[0]
    others = {
        "other_partition": _fingerprint(decode, table=_table(OTHER_PP8))[0],
        "no_draft": _fingerprint(decode, table=_table(draft=0))[0],
        "offset_2": _fingerprint(decode, table=_table(offset=2))[0],
    }
    assert others == OTHER_TABLE_GOLDEN
    assert len({per_layer, grouped, *others.values()}) == 5


# ---------------------------------------------------------------------------
# The connector: TPU_RAIDEN_POOL_TAGS_PER_STAGE and the stage partition.
# ---------------------------------------------------------------------------


class _ManifestBuilt(Exception):
    """Admission built the manifest; nothing past it is exercised."""


def _glm52(worker, *, mtp=True, **config):
    """GLM-5.2's config facts on ``worker``; ``mtp`` runs the MTP draft."""
    for name, value in {**GLM52_CONFIG, **config}.items():
        setattr(worker.vllm_config.model_config.hf_config, name, value)
    worker.vllm_config.speculative_config = (
        SimpleNamespace(method="mtp") if mtp else None
    )
    return worker


def _pp_stage_worker(**glm52):
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=PP, block_size=PAGE)
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": DCP,
        "destination_cp_kv_cache_interleave_size": PAGE,
    }
    return _glm52(worker, **glm52)


def _dcp_decode_worker(**glm52):
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=DCP, is_producer=False, block_size=PAGE
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = DCP
    worker.vllm_config.parallel_config.cp_kv_cache_interleave_size = PAGE
    return _glm52(worker, **glm52)


def _admit(
    worker,
    layers,
    *,
    stage=0,
    per_stage=False,
    per_layer=True,
    declared="",
    vllm_partition=None,
    sal=None,
    indexer=_has_indexer,
):
    """Runs GLM admission up to the manifest; returns it and the builder's
    keyword arguments. ``sal`` defaults to what admission accepts: on the
    decode the SEQ_ALONG_LANE indexer page, on a pipeline stage STAGE_SAL."""
    if sal is None:
        sal = STAGE_SAL if worker.is_producer else True
    worker.named_kv_caches = _caches(layers, sal=sal, indexer=indexer)
    build = rpm.build_glm_mla_pool_manifest
    with (
        patch.object(worker, "_raiden_stage3_enabled", return_value=True),
        patch.object(worker, "_maybe_host_reshard_store"),
        patch.object(worker, "_raiden_glm_admission_topology", return_value="admitted"),
        patch(f"{_MOD}._resolved_reshard_controller_address", return_value="c:1"),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=sal),
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", per_layer, create=True
        ),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_STAGE", per_stage, create=True
        ),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_PRODUCER_STAGE_LAYERS", declared, create=True
        ),
        patch("vllm.envs.VLLM_PP_LAYER_PARTITION", vllm_partition, create=True),
        patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=SimpleNamespace(rank_in_group=stage),
        ),
        patch.object(rpm, "build_glm_mla_pool_manifest", wraps=build) as builder,
        patch.object(
            rpm, "verify_storage_binding", side_effect=_ManifestBuilt
        ) as verify,
        pytest.raises(_ManifestBuilt),
    ):
        worker._admit_raiden_glm_kv_cache(MagicMock(kv_cache_raw_tensors=()))
    return verify.call_args.kwargs["manifest"], builder.call_args.kwargs


def _pools(manifest):
    return [
        (pool.tag, pool.layer_name, pool.storage_index, pool.regions)
        for pool in manifest.pools
    ]


def _transfer_tags(manifest):
    with patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True):
        return list(TPURaidenConnectorWorker._measure_glm_tag_geometry(manifest))


@pytest.mark.parametrize("stage", [0, 7])
def test_flag_off_admits_todays_per_layer_manifest(stage):
    worker = _pp_stage_worker()
    manifest, kwargs = _admit(worker, _stage_layers(stage), stage=stage)
    # The builder call is the per-layer one, argument for argument.
    assert "stage_layer_counts" not in kwargs
    assert "pipeline_stage" not in kwargs
    assert worker._raiden_pool_tag_layers is None
    assert _pools(manifest) == _pools(_manifest(_stage_layers(stage), sal=STAGE_SAL))
    tags = _transfer_tags(manifest)
    assert all(rtags.split_layer_tag(tag)[1] is not None for tag in tags)
    assert len(tags) == 2 * len(_stage_layers(stage)) + sum(
        map(_has_indexer, _stage_layers(stage))
    )


@pytest.mark.parametrize("stage", range(PP))
def test_a_pipeline_stage_derives_the_partition_from_its_split(stage):
    worker = _pp_stage_worker()
    manifest, kwargs = _admit(worker, _stage_layers(stage), stage=stage, per_stage=True)
    assert kwargs["stage_layer_counts"] == GLM_PP8
    assert kwargs["pipeline_stage"] == stage
    # The whole table, the stages it does not hold included.
    assert worker._raiden_pool_tag_layers == GLM_PP8_TAG_LAYERS
    assert _pools(manifest) == _pools(
        _manifest(_stage_layers(stage), stages=GLM_PP8, stage=stage, sal=STAGE_SAL)
    )
    assert _transfer_tags(manifest) == [f"{name}.s{stage}" for name in CLASSES]


def test_every_pipeline_stage_registers_the_run_stage_tag_fingerprint():
    # Each PP8 stage's own admission at the default split, then the layout
    # fingerprint its worker registers with the run's wheels: every stage
    # registers the stage-tag literal the decode leg registers too.
    measured = rlf.measured_glm_layout_fingerprint

    def run_wheels(*args, **kwargs):
        kwargs["package_version"] = _run_wheels
        return measured(*args, layout_getter=_glm_layout_getter, **kwargs)

    for stage in range(PP):
        worker = _pp_stage_worker()
        worker.vllm_config.cache_config.cache_dtype = "auto"
        manifest, _ = _admit(worker, _stage_layers(stage), stage=stage, per_stage=True)
        assert _transfer_tags(manifest) == [f"{name}.s{stage}" for name in CLASSES]
        with (
            patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
            patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
            patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=False),
            patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=STAGE_SAL),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True),
            patch.object(rlf, "measured_glm_layout_fingerprint", run_wheels),
        ):
            worker._stage3_kimi = False
            fingerprint, payload, page_tokens = worker._measure_stage3_layout(manifest)
        assert page_tokens == PAGE
        assert payload["indexer_layout"] == "seq_along_lane"
        assert payload["pool_tag_layers"] == {
            tag: list(layers) for tag, layers in GLM_PP8_TAG_LAYERS.items()
        }
        assert fingerprint == STAGE_TAG_GOLDEN[("run", "interleaved")]


def test_a_pipeline_stage_follows_vllm_pp_layer_partition():
    worker = _pp_stage_worker()
    manifest, kwargs = _admit(
        worker,
        range(0, 10),
        per_stage=True,
        vllm_partition=",".join(map(str, OTHER_PP8)),
    )
    assert kwargs["stage_layer_counts"] == OTHER_PP8
    assert worker._raiden_pool_tag_layers == _table(OTHER_PP8)
    assert manifest.tag_counts() == {
        "mla.nope.s0": 10,
        "mla.rope.s0": 10,
        "dsa.idx.s0": 4,
    }


def test_a_declared_partition_must_match_the_pipeline_split():
    worker = _pp_stage_worker()
    _admit(worker, _stage_layers(0), per_stage=True, declared="9,10,10,10,10,10,10,9")
    assert worker._raiden_pool_tag_layers == GLM_PP8_TAG_LAYERS
    with pytest.raises(ValueError, match="layer split 9,10,10,10,10,10,10,9"):
        _admit(
            _pp_stage_worker(),
            _stage_layers(0),
            per_stage=True,
            declared=",".join(map(str, OTHER_PP8)),
        )


def test_a_stage_holding_layers_its_split_does_not_give_it_is_refused():
    # Rank 1 of the pipeline holding stage 0's layers.
    with pytest.raises(rpm.ManifestError, match="gives it layers 9-18"):
        _admit(_pp_stage_worker(), _stage_layers(0), stage=1, per_stage=True)


def test_the_decode_groups_by_the_declared_partition():
    worker = _dcp_decode_worker()
    manifest, kwargs = _admit(
        worker, range(NUM_LAYERS), per_stage=True, declared="9,10,10,10,10,10,10,9"
    )
    assert kwargs["stage_layer_counts"] == GLM_PP8
    assert kwargs["pipeline_stage"] is None
    assert worker._raiden_pool_tag_layers == GLM_PP8_TAG_LAYERS
    tags = _transfer_tags(manifest)
    assert len(tags) == 24
    assert set(tags) == {f"{name}.s{stage}" for name in CLASSES for stage in range(PP)}


@pytest.mark.parametrize(
    ("declared", "per_layer", "message"),
    [
        ("", True, "set TPU_RAIDEN_PRODUCER_STAGE_LAYERS"),
        ("10,10,10,10,10,10,10,10", True, "covers 80 layers, but this model has 78"),
        ("9,10,x", True, "comma-separated integers"),
        ("9,10,10,10,10,10,10,9", False, "set TPU_RAIDEN_POOL_TAGS_PER_LAYER=1"),
    ],
)
def test_the_decode_refuses_to_guess_the_grouping(declared, per_layer, message):
    with pytest.raises(ValueError, match=message):
        _admit(
            _dcp_decode_worker(),
            range(NUM_LAYERS),
            per_stage=True,
            per_layer=per_layer,
            declared=declared,
        )


@pytest.mark.parametrize(
    ("leg", "message"),
    [
        # The decode runs the MTP draft but caches no draft layer.
        ("decode_without_draft", "mla.nope.s7: holds"),
        # The last stage caches a draft layer the config does not run.
        ("stage7_without_mtp", "mla.nope.s7: holds"),
        # Indexer layers other than the config's rule gives.
        ("decode_other_indexers", "dsa.idx.s0: holds"),
    ],
)
def test_admission_refuses_pools_the_config_does_not_give(leg, message):
    declared = "9,10,10,10,10,10,10,9"
    with pytest.raises(rpm.ManifestError, match=message):
        if leg == "decode_without_draft":
            _admit(_dcp_decode_worker(), range(78), per_stage=True, declared=declared)
        elif leg == "stage7_without_mtp":
            _admit(
                _pp_stage_worker(mtp=False),
                _stage_layers(7),
                stage=7,
                per_stage=True,
            )
        else:
            _admit(
                _dcp_decode_worker(),
                range(NUM_LAYERS),
                per_stage=True,
                declared=declared,
                indexer=_indexer_rule(2),
            )


def test_the_draft_layer_count_reads_the_speculative_config_directly():
    # The MTP method gives the checkpoint's draft layers; another method or
    # no speculative config gives none. The typed vLLM fields are read
    # directly: a config without them fails here instead of counting no
    # draft layer.
    worker = _dcp_decode_worker()
    assert worker._raiden_glm_draft_layers() == 1
    worker.vllm_config.speculative_config = SimpleNamespace(method="eagle3")
    assert worker._raiden_glm_draft_layers() == 0
    worker.vllm_config.speculative_config = None
    assert worker._raiden_glm_draft_layers() == 0
    worker.vllm_config.speculative_config = SimpleNamespace()
    with pytest.raises(AttributeError, match="method"):
        worker._raiden_glm_draft_layers()
    del worker.vllm_config.speculative_config
    with pytest.raises(AttributeError, match="speculative_config"):
        worker._raiden_glm_draft_layers()


def test_stage_tags_refuse_other_admissions():
    worker = _make_raiden_worker(tp_rank=0, tp_size=1)
    with (
        patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION", False, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_STAGE", True, create=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=False),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
        patch.object(worker, "_admit_raiden_hybrid_kv_cache") as hybrid,
        pytest.raises(ValueError, match="groups GLM pools only"),
    ):
        worker.register_runner(MagicMock())
    hybrid.assert_not_called()


def test_stage_tags_without_glm_admission_warn():
    worker = _make_raiden_worker(tp_rank=0, tp_size=1)
    with (
        patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", False, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_STAGE", True, create=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=False),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
        patch.object(worker, "_raiden_stage3_enabled", return_value=False),
        patch.object(worker, "_ensure_raiden_transfer_engine") as ensure,
        patch(f"{_MOD}.logger") as log,
    ):
        worker.register_runner(MagicMock())
    ensure.assert_called_once()
    (message,) = [
        call.args[0]
        for call in log.warning.call_args_list
        if "TPU_RAIDEN_POOL_TAGS_PER_STAGE" in call.args[0]
    ]
    assert "has no effect without Raiden GLM admission" in message


def test_the_fingerprint_declares_the_tag_table_only_when_grouped():
    with (
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True),
        patch.object(
            rlf, "measured_glm_layout_fingerprint", return_value=("fp", {})
        ) as measured,
    ):
        TPURaidenConnectorWorker._measure_raiden_glm_layout(
            "manifest",
            PAGE,
            indexer_seq_along_lane=True,
            pool_tag_layers=GLM_PP8_TAG_LAYERS,
        )
    measured.assert_called_once_with(
        "manifest",
        page_tokens=PAGE,
        hash_indexer=False,
        indexer_seq_along_lane=True,
        pool_tag_layers=GLM_PP8_TAG_LAYERS,
    )
    # The worker passes what admission recorded: the table, or None.
    for recorded in (GLM_PP8_TAG_LAYERS, None):
        worker = _pp_stage_worker()
        worker._raiden_pool_tag_layers = recorded
        with (
            patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
            patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
            patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=True),
            patch.object(
                TPURaidenConnectorWorker,
                "_measure_raiden_glm_layout",
                return_value=("fp", {}),
            ) as layout,
        ):
            worker._measure_stage3_layout("manifest")
        assert layout.call_args.kwargs["pool_tag_layers"] == recorded


class _ComparingController:
    """The reshard service as the workers see it: it keeps each unit's
    registered layout fingerprint and refuses a transfer whose units
    registered different ones ("Layout fingerprint mismatch between source
    and destination")."""

    def __init__(self):
        self.fingerprints = {}

    @staticmethod
    def _key(unit):
        return tuple(sorted(vars(unit).items()))

    def register_work_unit(self, *, unit, layout_fingerprint, **_):
        self.fingerprints[self._key(unit)] = layout_fingerprint

    def start_transfer(self, *, src_units, dst_units, **_):
        seen = {self.fingerprints[self._key(u)] for u in [*src_units, *dst_units]}
        if len(seen) != 1:
            raise RuntimeError(
                "Layout fingerprint mismatch between source and destination"
            )
        return True


def _admitted_leg(
    is_producer, *, per_stage=True, mtp=True, offset=3, declared="9,10,10,10,10,10,10,9"
):
    """One leg run through real admission (the producer's last stage, or the
    DCP decode) with the packed-row indexer page on both legs; returns the
    worker and its manifest."""
    if is_producer:
        worker = _pp_stage_worker(mtp=mtp, index_skip_topk_offset=offset)
        layers = _stage_layers(7, draft=mtp)
        manifest, _ = _admit(
            worker,
            layers,
            stage=7,
            per_stage=per_stage,
            sal=False,
            indexer=_indexer_rule(offset),
        )
    else:
        worker = _dcp_decode_worker(mtp=mtp, index_skip_topk_offset=offset)
        layers = range(NUM_LAYERS if mtp else 78)
        manifest, _ = _admit(
            worker,
            layers,
            per_stage=per_stage,
            declared=declared,
            sal=False,
            indexer=_indexer_rule(offset),
        )
    return worker, manifest


def _register(controller, worker, manifest):
    """An admitted leg's real layout measure and work-unit registration."""
    worker.runner = SimpleNamespace(model=None)
    worker._new_raiden_controller_facade = MagicMock(return_value=controller)
    worker._new_raiden_id = MagicMock(
        side_effect=lambda fields: SimpleNamespace(**fields)
    )
    worker._local_raiden_transfer_rank = MagicMock(return_value=0)
    worker._validate_stage3_transfer_parallelism = MagicMock()
    with (
        patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_ADMISSION", True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_IMPL", "controller"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", ""),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=False),
    ):
        worker._register_raiden_stage3_work_unit(
            engine=_FakeAdmissionRaidenEngine(),
            manifest=manifest,
            controller_address="controller.test:27000",
        )
    return worker._raiden_work_unit, worker._raiden_layout_fingerprint_payload


# (producer leg, decode leg, refused): each leg's admission settings.
_PAIRINGS = {
    "grouped": ({}, {}, False),
    "per_layer": ({"per_stage": False}, {"per_stage": False}, False),
    "grouped_without_mtp": ({"mtp": False}, {"mtp": False}, False),
    "decode_off": ({}, {"per_stage": False}, True),
    "producer_off": ({"per_stage": False}, {}, True),
    "other_partition": ({}, {"declared": "10,10,10,10,10,10,9,9"}, True),
    # A draft layer on one leg only: the decode drafts, the producer does not.
    "decode_extra_draft": ({"mtp": False}, {}, True),
    "producer_extra_draft": ({}, {"mtp": False}, True),
    # Another indexer layer set on one leg (index_skip_topk_offset 2).
    "other_indexer_set": ({}, {"offset": 2}, True),
}


@pytest.mark.parametrize("pairing", sorted(_PAIRINGS))
def test_a_mismatched_tag_table_is_refused_at_transfer_start(monkeypatch, pairing):
    producer_leg, decode_leg, refused = _PAIRINGS[pairing]
    measured = rlf.measured_glm_layout_fingerprint

    def stand_in_versions(*args, **kwargs):
        kwargs["package_version"] = _glm_versions
        return measured(*args, layout_getter=_glm_layout_getter, **kwargs)

    controller = _ComparingController()
    # Both legs pass admission: each holds what its own config gives.
    src_worker, src_manifest = _admitted_leg(True, **producer_leg)
    dst_worker, dst_manifest = _admitted_leg(False, **decode_leg)
    monkeypatch.setattr(rlf, "measured_glm_layout_fingerprint", stand_in_versions)
    src, src_payload = _register(controller, src_worker, src_manifest)
    dst, dst_payload = _register(controller, dst_worker, dst_manifest)
    for leg, payload in ((producer_leg, src_payload), (decode_leg, dst_payload)):
        assert ("pool_tag_layers" in payload) == leg.get("per_stage", True)
    start = functools.partial(
        TPURaidenConnectorWorker._start_stage3_transfer_with_d5_retry,
        controller,
        src_units=[src],
        dst_units=[dst],
        req_id="probe",
        uuid=1,
    )
    with patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0):
        if refused:
            with pytest.raises(RuntimeError, match="Layout fingerprint mismatch"):
                start()
        else:
            assert start() is True


def _registered_spans(stage, manifest, *, num_tokens, src_ids):
    """A pipeline stage worker's Stage-3 span registration for one request."""
    worker = _pp_stage_worker()
    with patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True):
        worker._stage3_row_geometry = worker._measure_glm_tag_geometry(manifest)
    facade = _FakeRaidenControllerFacade()
    worker._raiden_controller_facade = facade
    worker._raiden_controller_address = "prefill.test:27000"
    worker._raiden_work_unit = SimpleNamespace(job_name="prefill", rank=stage)
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["request"] = SimpleNamespace(
        uuid=123,
        local_block_ids=list(src_ids),
        num_tokens=num_tokens,
        expiration_time=1e20,
    )
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", PP, create=True),
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
        patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=SimpleNamespace(rank_in_group=stage),
        ),
    ):
        worker._register_stage3_request_row_spans(meta)
    (call,) = facade.register_request_blocks_calls
    return call


@pytest.mark.parametrize("num_tokens", [1, 2049, 3 * 2048 + 300])
@pytest.mark.parametrize("stage", [0, 7])
def test_a_stage_tag_declares_its_class_spans_once(stage, num_tokens):
    # One registration per stage tag, byte for byte the registration of any of
    # its layers' per-layer tags: the same destination-page-agnostic byte
    # space, so the decode's per-tag prefix clip (cached pages times the
    # class's page bytes) cuts a stage tag as it cuts a layer tag.
    src_ids = list(range(40, 40 + -(-num_tokens // PAGE)))
    layers = _stage_layers(stage)
    grouped = _registered_spans(
        stage,
        _manifest(layers, stages=GLM_PP8, stage=stage),
        num_tokens=num_tokens,
        src_ids=src_ids,
    )
    per_layer = _registered_spans(
        stage, _manifest(layers), num_tokens=num_tokens, src_ids=src_ids
    )
    assert grouped["block_ids"] == per_layer["block_ids"] == src_ids
    assert [reg.tag for reg in grouped["pool_spans"]] == [
        f"{name}.s{stage}" for name in CLASSES
    ]
    by_tag = {reg.tag: reg for reg in per_layer["pool_spans"]}
    assert len(by_tag) == len(per_layer["pool_spans"])
    for reg in grouped["pool_spans"]:
        assert reg.dst_space_version == 1
        name = rtags.class_tag(reg.tag)
        for layer in layers:
            layer_reg = by_tag.get(rtags.layer_tag(name, layer))
            if layer_reg is not None:
                assert dataclasses.replace(reg, tag=layer_reg.tag) == layer_reg


# ---------------------------------------------------------------------------
# The decode's side of a load: one destination list and one clip per tag.
# ---------------------------------------------------------------------------

# Page bytes per class of the caches above: a 512-byte nope row per token, a
# 512-byte rope row per eight tokens, and the SEQ_ALONG_LANE indexer page.
CLASS_PAGE_BYTES = {
    "mla.nope": PAGE * 512,
    "mla.rope": PAGE // 8 * 512,
    "dsa.idx": SAL_PAGE_BYTES,
}


def _decode_geometry(stages):
    return _geometry_of(_manifest(range(NUM_LAYERS), stages=stages))


def _geometry_of(manifest):
    with patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True):
        return TPURaidenConnectorWorker._measure_glm_tag_geometry(manifest)


@pytest.mark.parametrize("prefix_pages", [1, 3])
def test_the_decode_clips_every_stage_tag_by_its_class_page_bytes(prefix_pages):
    # A suffix pull past prefix_pages cached scheduler blocks clips each stage
    # tag by that many pages of its class, exactly as it clips each of the
    # class's per-layer tags.
    grouped = _decode_geometry(GLM_PP8)
    per_layer = _decode_geometry(None)
    assert len(grouped) == 24
    assert len(per_layer) == 180
    skip_tokens = prefix_pages * PAGE * DCP
    grouped_skips = _decode_tag_skips(
        {tag: geo[0] for tag, geo in grouped.items()},
        page_tokens=PAGE,
        dcp=DCP,
        skip_tokens=skip_tokens,
    )
    per_layer_skips = _decode_tag_skips(
        {tag: geo[0] for tag, geo in per_layer.items()},
        page_tokens=PAGE,
        dcp=DCP,
        skip_tokens=skip_tokens,
    )
    for tag, skip in grouped_skips.items():
        name = rtags.class_tag(tag)
        assert skip == prefix_pages * CLASS_PAGE_BYTES[name]
        assert {
            per_layer_skips[layer_tag]
            for layer_tag in per_layer_skips
            if rtags.class_tag(layer_tag) == name
        } == {skip}


@pytest.mark.parametrize(
    ("num_tokens", "prefix_blocks"), [(2 * PAGE * DCP, 1), (3 * PAGE * DCP + 300, 2)]
)
def test_a_suffix_pull_of_a_stage_tag_lands_like_native_pages(
    num_tokens, prefix_blocks
):
    # Stage 0's indexer tag (layers 0, 1, 2 and 6) under decode prefix
    # caching: the decode clips it by the cached pages, the producer's pages
    # past them land in the newly allocated pages byte-identical to what the
    # decode writes itself, and the adopted pages are never written.
    tag = "dsa.idx.s0"
    skip_tokens = prefix_blocks * PAGE * DCP
    num_src_pages = math.ceil(num_tokens / PAGE)
    num_dst_blocks = math.ceil(num_tokens / (PAGE * DCP))
    num_pages = 2 * max(num_src_pages, num_dst_blocks) + 3
    rng = np.random.default_rng([num_tokens, prefix_blocks])
    src_ids = [int(i) for i in rng.permutation(num_pages)[:num_src_pages]]
    dst_ids = [int(i) for i in rng.permutation(num_pages)[:num_dst_blocks]]
    cached_ids, suffix_ids = dst_ids[:prefix_blocks], dst_ids[prefix_blocks:]
    last = num_src_pages - 1

    call = _registered_spans(
        0,
        _manifest(_stage_layers(0), stages=GLM_PP8, stage=0),
        num_tokens=num_tokens,
        src_ids=src_ids,
    )
    (registration,) = [reg for reg in call["pool_spans"] if reg.tag == tag]
    skips = _decode_tag_skips(
        {tag: _decode_geometry(GLM_PP8)[tag][0]},
        page_tokens=PAGE,
        dcp=DCP,
        skip_tokens=skip_tokens,
    )
    assert skips == {tag: prefix_blocks * SAL_PAGE_BYTES}

    records = np.random.default_rng([num_tokens, prefix_blocks, 1]).integers(
        0, 256, size=(num_tokens, RECORD_BYTES), dtype=np.uint8
    )
    src_cache = _producer_cache(records, src_ids, num_pages)
    dst = [np.zeros((num_pages, SAL_PAGE_BYTES), dtype=np.uint8) for _ in range(DCP)]
    for pages in dst:
        pages[cached_ids] = _CACHED
    dst = _replay(
        registration,
        dcp=DCP,
        live=SAL_PAGE_BYTES,
        dst_ids=suffix_ids,
        src_pages=src_cache.reshape(num_pages, SAL_PAGE_BYTES),
        num_pages=num_pages,
        tag_skip=skips[tag],
        dst=dst,
    )
    native = _native_decode_caches(records, dst_ids, num_pages)
    for rank in range(DCP):
        assert (dst[rank][cached_ids] == _CACHED).all()
        for local_page in range(prefix_blocks, num_dst_blocks):
            block = dst_ids[local_page]
            if local_page * DCP + rank <= last:
                np.testing.assert_array_equal(
                    dst[rank][block], native[rank][block].reshape(-1)
                )


def _load(uuid, local_block_ids, skip_tokens=0):
    # A four-scheduler-block prompt; a suffix pull lists only the pages past
    # the cached prefix.
    return _Stage3LoadMeta(
        uuid=uuid,
        source_req_id=f"src-{uuid}",
        local_block_ids=local_block_ids,
        num_tokens=4 * PAGE * DCP - 1,
        src_controller_address="prefill-controller.test:27000",
        src_job_name="prefill",
        src_engine_id="producer-engine",
        src_data_replica_idx=0,
        src_parallelism=PP,
        skip_tokens=skip_tokens,
    )


@pytest.mark.parametrize("synchronous", [False, True])
def test_the_decode_lists_its_pages_once_per_stage_tag(synchronous):
    # On the wire: 24 tags, so the destination list is 24 x P long (180 x P
    # under per-layer tags), one page count per tag, and a suffix pull clips
    # each tag by its class's page bytes; a full pull sends no clip.
    facade = MagicMock()
    facade.start_transfer.return_value = True
    worker = _make_raiden_worker(
        is_producer=False, block_size=PAGE, tp_rank=0, tp_size=DCP
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = DCP
    worker._raiden_work_unit = MagicMock()
    worker._stage3_row_geometry = _decode_geometry(GLM_PP8)
    worker._stage3_source_facades["prefill-controller.test:27000"] = facade
    meta = TPUConnectorMetadata()
    meta.reqs_to_load["dst-suffix"] = _load(997, [52, 53], skip_tokens=2 * PAGE * DCP)
    meta.reqs_to_load["dst-full"] = _load(998, [50, 51, 52, 53])
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch.object(
            worker,
            "_require_stage3_controller",
            return_value=(MagicMock(), "10.0.0.2:28000"),
        ),
        patch.object(worker, "_stage3_source_work_units", return_value=[MagicMock()]),
        patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
    ):
        worker._submit_stage3_loads(meta, MagicMock(), synchronous=synchronous)
        _flush_stage3_submits(worker)

    by_uuid = {
        call.kwargs["uuid"]: call.kwargs
        for call in facade.start_transfer.call_args_list
    }
    tags = list(worker._stage3_row_geometry)
    assert set(tags) == {f"{name}.s{stage}" for name in CLASSES for stage in range(PP)}
    clipped = by_uuid[997]
    assert clipped["transfer_pool_tags"] == tags
    assert clipped["dst_device_block_ids"] == [52, 53] * 24
    assert clipped["dst_block_counts"] == [2] * 24
    assert clipped["dst_skip_bytes"] == [
        2 * CLASS_PAGE_BYTES[rtags.class_tag(tag)] for tag in tags
    ]
    full = by_uuid[998]
    assert full["transfer_pool_tags"] == tags
    assert full["dst_device_block_ids"] == [50, 51, 52, 53] * 24
    assert "dst_skip_bytes" not in full
    assert worker._failed_recving == set()


def test_stage_tag_vars_stay_out_of_the_compile_cache_key(monkeypatch):
    # They only name pools in the KV-transfer manifest: setting them must not
    # change the compile-cache key, so a grouped and an ungrouped boot share
    # one compile cache.
    from vllm_torchtpu.compilation import tpu_compiler

    names = ("TPU_RAIDEN_POOL_TAGS_PER_STAGE", "TPU_RAIDEN_PRODUCER_STAGE_LAYERS")
    assert set(names) <= tpu_compiler._TPU_COMPILE_ENV_IGNORED
    for name in names:
        monkeypatch.delenv(name, raising=False)
    unset = tpu_compiler._tpu_compile_env_factors()
    assert not set(names) & set(unset)
    monkeypatch.setenv("TPU_RAIDEN_POOL_TAGS_PER_STAGE", "1")
    monkeypatch.setenv("TPU_RAIDEN_PRODUCER_STAGE_LAYERS", "9,10,10,10,10,10,10,9")
    assert tpu_compiler._tpu_compile_env_factors() == unset
