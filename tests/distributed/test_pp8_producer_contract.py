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
"""Wire contract between a PP 8 x TP 1 MiniMax M3 producer built from another
source tree and this tree's TP 8 / DCP 8 decode (`pp8_contract_dump.py`).

Each peer is dumped by a subprocess running its own tree's connector code:

- ``PD_CONTRACT_PRODUCER_TREE``: root (``src/`` + ``tests/``) of the
  producer's tree, run with the model-plan profile
  ``PD_CONTRACT_PRODUCER_PROFILE`` (default: the PP 8 -s18kx-nra profile).
- ``PD_CONTRACT_BASELINE_TREE`` (optional): root of the tree this decode was
  ported from; the TP 8 producer pairing must dump identically in both.

The request-owned scenarios (``owned_dumps``, with and without the DSpark
draft) pair the producer tree's PP 8 stages, built for a request-owned decode
(``destination_kv_rank_partitions=8``, packed staging off, per-layer tags),
with this tree's TP 8 / DCP 1 decode at ``kv_rank_partitions=8``, and require
this tree's own PP 8 producer to dump the same wire.

Without ``PD_CONTRACT_PRODUCER_TREE`` the module skips.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden.tags import draft_tag_owner

HERE = Path(__file__).resolve().parent
TREE = HERE.parent.parent
DUMP = HERE / "pp8_contract_dump.py"

PRODUCER_TREE = os.environ.get("PD_CONTRACT_PRODUCER_TREE")
BASELINE_TREE = os.environ.get("PD_CONTRACT_BASELINE_TREE")
PRODUCER_PROFILE = os.environ.get(
    "PD_CONTRACT_PRODUCER_PROFILE",
    "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-nra",
)
# The producer's Raiden staging environment (PREFILL_EXTRA_ENV).
PRODUCER_ENV = "TPU_RAIDEN_STAGING_DMA=1"
# This tree's decode model plan: the s18c2 D profile (its TPU_MINIMAX_M3_*
# recipe values are knobs there).
CONSUMER_PROFILE = "agentx-disagg-decode-s18c2"
# The decode environment of the s18c2 D legs (DECODE_EXTRA_SERVER_ENV) minus
# the TPU_MINIMAX_M3_* variables (`CONSUMER_PROFILE`), with the Stage-3 wire
# DMA off (a PP producer packs the XLA row layout) and chunked pulls on (the
# producer registers 4096-token chunks).
S18C2_DECODE_ENV = (
    "TPU_MOE_DECODE_STREAM_FOLD_OVERLAP=1",
    "TPU_MOE_DECODE_STREAM_FOLD_OVERLAP_MIN_TOKENS=192",
    "VLLM_TPU_MOE_REDUNDANT_PLACEMENT=builtin:minimax_m31_agentx_perm_r5_rx2",
    "TPU_RAIDEN_STAGING_DMA=1",
    "TPU_RAIDEN_STAGING_WIDE_PAGE_DMA=1",
    "TPU_RAIDEN_STAGE3_WIRE_DMA=0",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB=1024",
    "TPU_SPEC_SYNTHETIC_INGRAPH_RNG=0",
    "TPU_SPEC_SYNTHETIC_HEAD_FUSION=0",
    "TPU_SPEC_VERIFY_ROW_SPLIT=1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS=32",
    "TPU_SPEC_VERIFY_ROW_SPLIT_SLICE=1",
    "TPU_SAMPLER_KEYED_ROW_SPLIT=1",
    "VLLM_TPU_KV_LOAD_STARTS_PER_STEP=4",
    "TPU_SPEC_GATHER_IN_BOUNDS=1",
    "TPU_SAMPLER_TOP_P_SKIP_PAD=1",
    "TPU_MOE_REPLICA_ASSIGN_FAST=1",
    "TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN=1",
    "TPU_TP_QAR_MIN_TOKENS=0",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE=bf16",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS=384",
    "TPU_TP_AR_QDQ_ROWS=0",
    "TPU_TP_PAIR_REDUCE_SCATTER_WIRE=bf16",
    "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY=0",
    "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY=0",
    "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE=e4m3",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS=512",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE=1",
    "TPU_SPEC_VERIFY_GLUE_TRIM=1",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS=8",
    "TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS=8",
    "TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB=64",
)

pytestmark = pytest.mark.skipif(
    not PRODUCER_TREE, reason="set PD_CONTRACT_PRODUCER_TREE to the producer's tree"
)


def _dump(tree, scenario, tmp_path, *, env=(), **extra):
    tree = Path(tree)
    out = tmp_path / f"{tree.name}-{scenario}-{len(list(tmp_path.iterdir()))}.json"
    run_env = dict(os.environ)
    run_env.update(
        PYTHONPATH=f"{tree / 'src'}:{tree}",
        JAX_PLATFORMS="cpu",
        PD_CONTRACT_ENV=",".join(env),
        **extra,
    )
    proc = subprocess.run(
        [sys.executable, str(DUMP), scenario, str(out)],
        cwd=tree,
        env=run_env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def dumps(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pp8_contract")
    producer = _dump(
        PRODUCER_TREE, "pp8_producer", tmp, env=(PRODUCER_ENV,),
        PD_CONTRACT_PRODUCER_PROFILE=PRODUCER_PROFILE,
    )  # fmt: skip
    consumer = _dump(
        TREE, "pp8_consumer", tmp, env=S18C2_DECODE_ENV,
        PD_CONTRACT_CONSUMER_PROFILE=CONSUMER_PROFILE,
        PD_CONTRACT_LOAD_PARAMS=json.dumps(producer["load_params"]),
    )  # fmt: skip
    return producer, consumer, tmp


def test_layout_fingerprint_and_topology_match(dumps):
    producer, consumer, _ = dumps
    stages, ranks = producer["stages"], consumer["ranks"]
    assert len(stages) == 8 and len(ranks) == 8
    prints = {s["unit"]["layout_fingerprint"] for s in stages}
    prints |= {r["unit"]["layout_fingerprint"] for r in ranks}
    assert len(prints) == 1 and None not in prints
    assert [s["unit"]["transfer_rank"] for s in stages] == list(range(8))
    assert [r["unit"]["transfer_rank"] for r in ranks] == list(range(8))
    assert {s["topology"] for s in stages} == {"pp8_prefill"}
    assert {r["topology"] for r in ranks} == {"tp8dp1dcp8_decode"}


def test_destination_geometry_matches(dumps):
    """TPU_RAIDEN_DST_SHARDS / destination DCP / interleave of the producer
    are the decode's TP / DCP / interleave, and every stage lowers for
    that DCP."""
    producer, consumer, _ = dumps
    params = producer["load_params"]
    assert params["dst_tp_size"] == 8 == len(consumer["ranks"])
    assert params["dst_dcp_size"] == 8
    assert {r["interleave"] for r in consumer["ranks"]} == {
        params["dst_interleave_size"]
    }
    assert {s["lowering"]["dst_dcp_size"] for s in producer["stages"]} == {8}


def test_packed_row_and_tag_format_match(dumps):
    """One whole-row tag: every stage registers ``mm3.packed`` at one pool
    geometry (the largest stage row) and lowers into the decode's row size;
    the decode registers ``mm3.packed`` (slot 0) over its stage-major row."""
    producer, consumer, _ = dumps
    row_bytes = {r["packed_row"]["row_bytes"] for r in consumer["ranks"]}
    assert len(row_bytes) == 1
    (row_bytes,) = row_bytes
    geometries = set()
    for stage in producer["stages"]:
        ((tag, _, stride, live),) = stage["pools"]
        assert tag == "mm3.packed"
        geometries.add((stride, live))
        assert [layer["tag"] for layer in stage["lowering"]["layers"]] == [tag]
        assert {layer["dst_live_bytes"] for layer in stage["lowering"]["layers"]} == {
            row_bytes
        }
    assert len(geometries) == 1
    for rank in consumer["ranks"]:
        assert rank["slot0_tags"] == ["mm3.packed"]
        assert rank["pools"][0][0] == "mm3.packed"
        assert rank["row_geometry"]["mm3.packed"] == [row_bytes, row_bytes]
        assert rank["packed_row"] == consumer["ranks"][0]["packed_row"]


@pytest.mark.parametrize("num_tokens", ["1", str(13 * 128 + 5), str(64 * 128)])
def test_stage_spans_fill_every_decode_row_once(dumps, num_tokens):
    """Over all 8 stages (target caches stage-major, the draft head-major on
    the last), every byte of each decode rank's rows is written exactly
    once, within its rows."""
    producer, consumer, _ = dumps
    row_bytes = consumer["ranks"][0]["packed_row"]["row_bytes"]
    pages = math.ceil(int(num_tokens) / 128)
    rows_per_unit = math.ceil(pages / 8)
    written = {u: [] for u in range(8)}
    draft_spans = 0
    for stage in producer["stages"]:
        for reg in stage["spans"][num_tokens]:
            for unit, off, size, _blk, _src, count, _ss, dst_stride in reg["spans"]:
                for i in range(count):
                    written[unit].append((off + i * dst_stride, size))
        draft_spans += sum(
            len(layer["draft_pages"]) for layer in stage["lowering"]["layers"]
        )
    assert draft_spans == 1  # the draft rides the last stage
    for unit, spans in written.items():
        end = 0
        for off, size in sorted(spans):
            assert off == end, (unit, off, end)
            end = off + size
        assert end == rows_per_unit * row_bytes, unit


def test_draft_layout_matches(dumps):
    """The last stage ships the DSpark draft head-major to the decode's
    draft ranks (DST_DCP // draft KV heads ranks per head) at the draft
    entry of the decode's row; every other stage's runs are the decode
    row's entries of that stage's layers (stage-major)."""
    producer, consumer, _ = dumps
    last = producer["stages"][-1]
    assert last["knobs"]["pp_draft_kv_head_major"] is True
    assert last["lowering"]["draft_heads"] * last["lowering"]["draft_head_ranks"] == 8
    entries = consumer["ranks"][0]["packed_row"]["entries"]
    (draft,) = [e for e in entries if e["tag"] == "mm3.draft"]
    ((layer,),) = [s["lowering"]["layers"] for s in producer["stages"][-1:]]
    (page,) = layer["draft_pages"]
    assert (page["dst_offset_bytes"], page["size_bytes"]) == (
        draft["offset_bytes"],
        draft["page_bytes"],
    )
    # Stage-major: stage s's first run starts at its first layer's entry.
    first_layer = 0
    for stage, count in zip(producer["stages"], (9, 9, 8, 8, 8, 8, 8, 2), strict=True):
        (seg, *_) = stage["lowering"]["layers"][0]["segments"]
        (entry,) = [
            e
            for e in entries
            if e["layer_name"] == f"model.layers.{first_layer}.self_attn.attn"
        ]
        assert seg["dst_offset_bytes"] == entry["offset_bytes"]
        first_layer += count


def test_chunked_pull_params_admitted(dumps):
    producer, consumer, _ = dumps
    params = producer["load_params"]
    assert params["stage3_chunk_tokens"] == 4096
    assert consumer["chunked_pull_supported"] is True
    assert consumer["load_params_reason"] is None
    assert consumer["load_params_chunk_tokens"] == 4096


def test_stage3_wire_dma_must_be_off(dumps):
    """TPU_RAIDEN_STAGE3_WIRE_DMA=1 (the s18c2 TP-producer setting) changes
    the decode's layout fingerprint: the pairing fails closed."""
    producer, _, tmp = dumps
    env = [
        "TPU_RAIDEN_STAGE3_WIRE_DMA=1"
        if e.startswith("TPU_RAIDEN_STAGE3_WIRE_DMA=")
        else e
        for e in S18C2_DECODE_ENV
    ]
    wire = _dump(
        TREE, "pp8_consumer", tmp, env=env,
        PD_CONTRACT_CONSUMER_PROFILE=CONSUMER_PROFILE,
    )  # fmt: skip
    assert (
        wire["ranks"][0]["unit"]["layout_fingerprint"]
        != producer["stages"][0]["unit"]["layout_fingerprint"]
    )


@pytest.mark.skipif(not BASELINE_TREE, reason="set PD_CONTRACT_BASELINE_TREE")
@pytest.mark.parametrize("env", ["s18c2", "none"])
def test_tp_producer_pairing_unchanged(dumps, env):
    """A TP 8 producer and the TP 8 / DCP 8 decode register, fingerprint and
    lower exactly as on the baseline tree (s18c2 env with its wire DMA on,
    and no env)."""
    _, _, tmp = dumps
    pairs = ()
    if env == "s18c2":
        wire = "TPU_RAIDEN_STAGE3_WIRE_DMA="
        pairs = tuple(
            f"{wire}1" if e.startswith(wire) else e
            for e in S18C2_DECODE_ENV
            if not e.startswith("TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB=")
        )
    assert _dump(BASELINE_TREE, "tp_pair", tmp, env=pairs) == _dump(
        TREE, "tp_pair", tmp, env=pairs
    )


def test_decode_matches_the_producer_trees_own_decode(dumps):
    """This decode under the s18c2 env and profile registers, fingerprints and
    admits exactly as the producer tree's own decode (its -cpull64 profile, or
    PD_CONTRACT_CONSUMER_PROFILE) does."""
    producer, consumer, tmp = dumps
    theirs = _dump(
        PRODUCER_TREE, "pp8_consumer", tmp, env=(PRODUCER_ENV,),
        PD_CONTRACT_CONSUMER_PROFILE=os.environ.get(
            "PD_CONTRACT_CONSUMER_PROFILE",
            "agentx-disagg-decode-r1-wide-c-dt3-r5-cpull64",
        ),
        PD_CONTRACT_LOAD_PARAMS=json.dumps(producer["load_params"]),
    )  # fmt: skip
    ours = dict(consumer)
    for d in (theirs, ours):
        d.pop("env", None)
        d.pop("profile", None)
    assert theirs == ours


# ---------------------------------------------------------------------------
# Request-owned decode (DDP3): PP 8 producer -> TP 8 / DCP 1 decode with
# kv_rank_partitions=8, packed staging off, per-layer pool tags.
# ---------------------------------------------------------------------------

OWNED_PARTITION = (9, 9, 8, 8, 8, 8, 8, 2)
OWNED_NUM_LAYERS = sum(OWNED_PARTITION)


@pytest.fixture(scope="module", params=["draft", "nodraft"])
def owned_dumps(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"pp8_owned_{request.param}")
    draft = "1" if request.param == "draft" else "0"
    producer = _dump(
        PRODUCER_TREE, "pp8_owned_producer", tmp, env=(PRODUCER_ENV,),
        PD_CONTRACT_PRODUCER_PROFILE=PRODUCER_PROFILE, PD_CONTRACT_DRAFT=draft,
    )  # fmt: skip
    consumer = _dump(
        TREE, "owned_consumer", tmp, PD_CONTRACT_DRAFT=draft,
        PD_CONTRACT_LOAD_PARAMS=json.dumps(producer["load_params"]),
    )  # fmt: skip
    return producer, consumer, tmp, draft == "1"


def _owned_stage_of(tag):
    """Pipeline stage of a per-layer tag (the draft layer rides the last
    stage)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

    _, layer = split_layer_tag(tag)
    lo = 0
    for stage, count in enumerate(OWNED_PARTITION):
        if layer < lo + count:
            return stage
        lo += count
    return len(OWNED_PARTITION) - 1


def _owned_pools(entry, num_tokens):
    """A stage's pool span registrations for one sample, over its part
    registrations (two with a draft: `tags.owned_part_req_id`); each part
    names the request's pages or, owning none, is empty."""
    pages = math.ceil(int(num_tokens) / 128)
    regs = entry["spans"][num_tokens]
    pools = []
    for reg in regs:
        assert reg["block_ids"] in (list(range(1000, 1000 + pages)), []), reg["req_id"]
        assert bool(reg["block_ids"]) == bool(reg["pool_spans"]), reg["req_id"]
        pools.extend(reg["pool_spans"])
    return regs, pools


def test_owned_fingerprint_and_topology_pair(owned_dumps):
    producer, consumer, _, _ = owned_dumps
    stages, ranks = producer["stages"], consumer["ranks"]
    assert len(stages) == 8 and len(ranks) == 8
    assert not any("refused" in s for s in stages), stages
    prints = {s["unit"]["layout_fingerprint"] for s in stages}
    prints |= {r["unit"]["layout_fingerprint"] for r in ranks}
    assert len(prints) == 1 and None not in prints
    assert [s["unit"]["transfer_rank"] for s in stages] == list(range(8))
    assert [r["unit"]["transfer_rank"] for r in ranks] == list(range(8))
    assert {s["topology"] for s in stages} == {"pp8_prefill_kvrp8"}
    assert {r["topology"] for r in ranks} == {"tp8dp1dcp1_decode_kvrp8"}
    assert not any(s["packed"] for s in stages)
    assert not any(r["packed"] for r in ranks)


def test_owned_load_params_admitted(owned_dumps):
    producer, consumer, _, _ = owned_dumps
    params = producer["load_params"]
    assert params["dst_kv_rank_partitions"] == 8
    assert (params["dst_tp_size"], params["dst_dcp_size"]) == (8, 1)
    assert "stage3_chunk_tokens" not in params
    assert consumer["load_params_reason"] is None


def test_owned_stage_pools_partition_the_decode_tags(owned_dumps):
    """Every decode tag is registered by exactly one stage (its layer's),
    at the decode's per-page geometry."""
    producer, consumer, _, draft = owned_dumps
    decode_geometry = consumer["ranks"][0]["row_geometry"]
    seen = {}
    for stage, entry in enumerate(producer["stages"]):
        for tag, geometry in entry["row_geometry"].items():
            assert tag not in seen
            seen[tag] = stage
            assert _owned_stage_of(tag) == stage, tag
            if not tag.startswith("mm3.draft"):
                assert geometry[0] == decode_geometry[tag][0], tag
    assert set(seen) == set(decode_geometry)
    # Request-owned draft slabs: the draft pool under one tag per owner
    # (`pool_manifest.request_owned_draft_slabs`), all on the last stage.
    draft_tags = [t for t in seen if t.startswith("mm3.draft")]
    assert len(draft_tags) == (8 if draft else 0)
    assert all(seen[t] == 7 for t in draft_tags)
    assert sorted(draft_tag_owner(t)[1] for t in draft_tags) == (
        list(range(8)) if draft else []
    )


@pytest.mark.parametrize("num_tokens", ["1", str(13 * 128 + 5), str(16 * 128)])
def test_owned_target_spans_land_whole_at_the_owner(owned_dumps, num_tokens):
    """Each stage ships every page c of each of its target tags to unit 0
    (the owner) at c * live of the owner's request-global space, once."""
    producer, consumer, _, _ = owned_dumps
    decode_geometry = consumer["ranks"][0]["row_geometry"]
    pages = math.ceil(int(num_tokens) / 128)
    tags = set()
    for entry in producer["stages"]:
        _, pools = _owned_pools(entry, num_tokens)
        for pool in pools:
            if pool["tag"].startswith("mm3.draft"):
                continue
            tags.add(pool["tag"])
            live = decode_geometry[pool["tag"]][0]
            assert pool["dst_space_version"] == 1
            assert [
                (unit, off, size, blk, src, count)
                for unit, off, size, blk, src, count, _ss, _ds in pool["spans"]
            ] == [(0, c * live, live, c, 0, 1) for c in range(pages)]
    assert tags == {t for t in decode_geometry if not t.startswith("mm3.draft")}


@pytest.mark.parametrize("num_tokens", ["1", str(13 * 128 + 5), str(16 * 128)])
def test_owned_draft_spans_fill_every_head_unit(owned_dumps, num_tokens):
    """The last stage's head-major draft reaches every decode rank (at its
    place in the owner-first unit rotation); each rank's draft request space
    (one split page per engine block) is written exactly once."""
    producer, consumer, _, draft = owned_dumps
    if not draft:
        for entry in producer["stages"]:
            _, pools = _owned_pools(entry, num_tokens)
            assert not [p for p in pools if p["tag"].startswith("mm3.draft")]
        return
    pages = math.ceil(int(num_tokens) / 128)
    # One draft slab tag per owner, same page geometry; the producer registers
    # identical (owner-blind) spans under each.
    consumer_draft = {
        t: g for t, g in consumer["ranks"][0]["row_geometry"].items()
        if t.startswith("mm3.draft")
    }  # fmt: skip
    assert len(consumer_draft) == 8
    assert len({tuple(g) for g in consumer_draft.values()}) == 1
    draft_tag = sorted(consumer_draft)[0]
    dst_page = consumer_draft[draft_tag][0]
    regs = []
    for stage, entry in enumerate(producer["stages"]):
        _, pools = _owned_pools(entry, num_tokens)
        for pool in pools:
            if pool["tag"].startswith("mm3.draft"):
                assert stage == 7 and pool["tag"] in consumer_draft
                regs.append(pool)
    assert sorted(p["tag"] for p in regs) == sorted(consumer_draft)
    # Owner o's slab tag addresses rank r at ordinal (r - o) mod 8, the rank's
    # place in the decode's owner-first rotation of its units: the same spans
    # per rank under every owner tag.
    by_rank = {}
    for p in regs:
        o = draft_tag_owner(p["tag"])[1]
        per_rank = {}
        for unit, *rest in p["spans"]:
            assert 0 <= unit < 8
            per_rank.setdefault((unit + o) % 8, []).append(tuple(rest))
        by_rank[o] = per_rank
    assert all(by_rank[o] == by_rank[0] for o in by_rank)
    pool = next(p for p in regs if p["tag"] == draft_tag)
    o = draft_tag_owner(draft_tag)[1]
    written = {u: [] for u in range(8)}
    for unit, off, size, *_ in pool["spans"]:
        written[(unit + o) % 8].append((off, size))
    for unit, spans in written.items():
        end = 0
        for off, size in sorted(spans):
            assert off == end, (unit, off, end)
            end = off + size
        assert end == pages * dst_page, unit
    last = producer["stages"][-1]
    assert last["knobs"]["pp_draft_kv_head_major"] in (True, None)
    p_draft, d_draft = last["owned_draft"], consumer["ranks"][0]["owned_draft"]
    assert (p_draft["head_ranks"], p_draft["split"]) == (
        d_draft["head_ranks"],
        d_draft["split"],
    )
    # Bytes per token-head match (the fingerprint leaves the draft out).
    p_live = last["row_geometry"][draft_tag][0]
    assert p_live // p_draft["page_token_heads"] == dst_page // d_draft["page_token_heads"]


def test_owned_decode_routes_to_the_owner(owned_dumps):
    """Owner = engine block // pages per rank; target tags and the owner's
    draft slab tags land at the owner-local ids; destination units list the
    owner first, then every rank when a draft rides along."""
    _, consumer, _, draft = owned_dumps
    for rank in consumer["ranks"]:
        route = rank["route"]
        ppr = rank["pages_per_rank"]
        assert route["owner"] == 5
        assert route["local"] == [b - 5 * ppr for b in route["engine_blocks"]]
        rotated = [f"u{(5 + k) % 8}" for k in range(8)]
        assert route["dst_units"] == (rotated if draft else ["u5"])
        assert len(set(route["dst_units"])) == len(route["dst_units"])
        draft_tags = [t for t in route["tags"] if t.startswith("mm3.draft")]
        assert [draft_tag_owner(t)[1] for t in draft_tags] == ([5] if draft else [])
        assert route["dst_blocks"] == route["local"] * len(route["tags"])
        assert route["dst_counts"] == [4] * len(route["tags"])
        # With a draft: two transfers, the target tags to the owner only,
        # the owner's draft slab tags to every unit (owner first).
        transfers = route["transfers"]
        if not draft:
            assert [t["dst_units"] for t in transfers] == [["u5"]]
            continue
        target, drafts = transfers
        assert (target["part"], drafts["part"]) == ("t", "d")
        assert target["dst_units"] == ["u5"] and drafts["dst_units"] == rotated
        assert not [t for t in target["tags"] if t.startswith("mm3.draft")]
        assert drafts["tags"] == draft_tags
        assert sorted(target["tags"] + drafts["tags"]) == sorted(route["tags"])
        assert target["req_id"] != drafts["req_id"]
        assert target["uuid"] != drafts["uuid"]


def _owned_sample(producer, consumer, num_tokens, sample):
    """The producer's registrations of one sample (request ``r<sample>``,
    uuid 100 + sample) with each stage as its own source unit, and the
    consumer route's transfers renamed to that request."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

    regs = []
    for stage, entry in enumerate(producer["stages"]):
        for reg in entry["spans"][num_tokens]:
            regs.append({**reg, "unit": f"s{stage}"})
    transfers = []
    for t in consumer["ranks"][0]["route"]["transfers"]:
        base, uuid = f"r{sample}", 100 + sample
        if t["part"] is not None:
            base = rtags.owned_part_req_id(base, t["part"])
            uuid = rtags.owned_part_uuid(uuid, t["part"])
        transfers.append(
            {**t, "req_id": base, "uuid": uuid, "src_units": [f"s{k}" for k in range(8)]}
        )
    live = {t: g[0] for t, g in consumer["ranks"][0]["row_geometry"].items()}
    return regs, transfers, live


# The consumer route's request has 4 pages: OWNED_SAMPLE_TOKENS[3].
_ROUTE_SAMPLE = (str(3 * 128 + 77), 3)


def test_owned_transfers_pass_the_controller_rules(owned_dumps):
    """The PP 8 producer's part registrations and the decode's transfers of
    one request pass the controller's preconditions
    (`raiden_controller_rules`, ~/mm31pd/s3/ddp3pp8/CONTROLLER_RULES.md):
    every tag of a transfer covers every destination unit with uniform
    extents, one transfer claims each registration, every stage registers
    every part."""
    from tests.distributed.raiden_controller_rules import check_transfers

    producer, consumer, _, draft = owned_dumps
    regs, transfers, live = _owned_sample(producer, consumer, *_ROUTE_SAMPLE)
    assert len(transfers) == (2 if draft else 1)
    for t in transfers:
        assert sum(r["req_id"] == t["req_id"] for r in regs) == 8, t["req_id"]
    assert {r["req_id"] for r in regs} == {t["req_id"] for t in transfers}
    check_transfers(transfers, regs, live)


def test_owned_single_transfer_breaks_the_controller_rules(owned_dumps):
    """The 12-17 TPU failure, on CPU: one transfer carrying target and draft
    tags to every unit leaves the target tags uncovered at units 1..7
    ("Destination block index 0 has no declared coverage for tag
    'mm3.kv.l0' at destination unit 1")."""
    from tests.distributed.raiden_controller_rules import (
        ControllerRuleError,
        check_transfers,
    )

    producer, consumer, _, draft = owned_dumps
    if not draft:
        return
    regs, transfers, live = _owned_sample(producer, consumer, *_ROUTE_SAMPLE)
    target, drafts = transfers
    merged = {
        "req_id": "r3",
        "uuid": 103,
        "src_units": target["src_units"],
        "dst_units": drafts["dst_units"],
        "tags": target["tags"] + drafts["tags"],
        "dst_blocks": target["dst_blocks"] + drafts["dst_blocks"],
        "dst_counts": target["dst_counts"] + drafts["dst_counts"],
    }
    by_unit = {}
    for r in regs:
        m = by_unit.setdefault(
            r["unit"],
            {"req_id": "r3", "uuid": 103, "unit": r["unit"], "block_ids": [], "pool_spans": []},
        )
        m["block_ids"] = m["block_ids"] or r["block_ids"]
        m["pool_spans"] += r["pool_spans"]
    with pytest.raises(ControllerRuleError, match=r"no declared coverage for tag 'mm3\.(kv|idx|scale)\.l\d+' at destination unit 1"):
        check_transfers([merged], list(by_unit.values()), live)


def test_owned_producer_wire_matches_across_trees(owned_dumps):
    """This tree's PP 8 owned producer registers, fingerprints and lowers
    exactly as the producer tree's (the P tarball speaks this wire)."""
    producer, _, tmp, draft = owned_dumps
    ours = _dump(
        TREE, "pp8_owned_producer", tmp, env=(PRODUCER_ENV,),
        PD_CONTRACT_DRAFT="1" if draft else "0",
    )  # fmt: skip
    for d in (producer, ours):
        d.pop("profile", None)
        for stage in d["stages"]:
            stage.pop("knobs", None)
    assert ours == producer


def test_owned_packed_staging_refused(owned_dumps):
    _, _, tmp, _ = owned_dumps
    refused = _dump(
        PRODUCER_TREE, "pp8_owned_producer", tmp, env=(PRODUCER_ENV,),
        PD_CONTRACT_PRODUCER_PROFILE=PRODUCER_PROFILE, PD_CONTRACT_PACKED_ROWS="64",
    )  # fmt: skip
    assert len(refused["stages"]) == 8
    assert all("packed staging" in s.get("refused", "") for s in refused["stages"])


# ---------------------------------------------------------------------------
# Chunked owned split: with kv_connector_extra_config.stage3_owned_chunk_tokens
# 4096 the producer tree registers each 4096-token chunk of a long request as
# its own two parts; this tree's decode pulls chunk by chunk.
# ---------------------------------------------------------------------------

OWNED_CHUNK_TOKENS = 4096


@pytest.fixture(scope="module")
def owned_chunk_dumps(tmp_path_factory):
    connector = Path(PRODUCER_TREE) / (
        "src/vllm_torchtpu/distributed/kv_transfer/tpu_connector.py"
    )
    if "stage3_owned_chunk_tokens" not in connector.read_text():
        pytest.skip("the producer tree has no chunked owned split")
    tmp = tmp_path_factory.mktemp("pp8_owned_chunk")
    producer = _dump(
        PRODUCER_TREE, "pp8_owned_producer", tmp, env=(PRODUCER_ENV,),
        PD_CONTRACT_PRODUCER_PROFILE=PRODUCER_PROFILE, PD_CONTRACT_DRAFT="1",
        PD_CONTRACT_OWNED_CHUNK_TOKENS=str(OWNED_CHUNK_TOKENS),
    )  # fmt: skip
    consumer = _dump(
        TREE, "owned_consumer", tmp, PD_CONTRACT_DRAFT="1",
        PD_CONTRACT_CHUNK_PAGES=str(OWNED_CHUNK_TOKENS // 128),
        PD_CONTRACT_LOAD_PARAMS=json.dumps(producer["load_params"]),
    )  # fmt: skip
    return producer, consumer


def test_owned_chunked_load_params_admitted(owned_chunk_dumps):
    """A request-owned decode with a draft takes chunked pulls without
    packed staging (the leader's per-source window paces them)."""
    producer, consumer = owned_chunk_dumps
    params = producer["load_params"]
    assert params["stage3_chunk_tokens"] == OWNED_CHUNK_TOKENS
    assert params["stage3_chunk_count"] == 2
    assert consumer["chunked_pull_supported"] is True
    assert consumer["load_params_reason"] is None


def test_owned_chunked_transfers_pass_the_controller_rules(owned_chunk_dumps):
    """Every stage registers both parts of every chunk
    (``r4.c<k>.own-{t,d}``, uuid ``owned_part_uuid(chunk_uuid(104, k))``);
    the decode's per-chunk transfers (two whole 32-page chunks, the 4-page
    tail) claim each once and pass the controller rules."""
    from tests.distributed.raiden_controller_rules import check_transfers
    from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan
    from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

    producer, consumer = owned_chunk_dumps
    num_tokens = str(2 * OWNED_CHUNK_TOKENS + 3 * 128 + 77)
    regs = []
    for stage, entry in enumerate(producer["stages"]):
        for reg in entry["spans"][num_tokens]:
            regs.append({**reg, "unit": f"s{stage}"})
    route = consumer["ranks"][0]["route"]
    transfers = []
    for k, chunk in enumerate(
        (route["chunk_transfers"], route["chunk_transfers"], route["transfers"])
    ):
        base = chunk_plan.chunk_req_id("r4", k)
        uuid = chunk_plan.chunk_uuid(104, k)
        for t in chunk:
            transfers.append(
                {
                    **t,
                    "req_id": rtags.owned_part_req_id(base, t["part"]),
                    "uuid": rtags.owned_part_uuid(uuid, t["part"]),
                    "src_units": [f"s{s}" for s in range(8)],
                }
            )
    assert len(transfers) == 6
    assert len({t["uuid"] for t in transfers}) == 6
    for t in transfers:
        assert sum(r["req_id"] == t["req_id"] for r in regs) == 8, t["req_id"]
    assert {r["req_id"] for r in regs} == {t["req_id"] for t in transfers}
    live = {t: g[0] for t, g in consumer["ranks"][0]["row_geometry"].items()}
    check_transfers(transfers, regs, live)
