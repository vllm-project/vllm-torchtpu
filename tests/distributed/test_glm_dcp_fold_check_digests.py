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
"""The fold's offline byte check (scripts/glm_dcp_fold_check_digests.py) at a
DCP16 producer and a DCP4 decode, on GLM-5.2's fp8 pool formats."""

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "glm_dcp_fold_check_digests.py"
)
SRC, DST, PAGE, IL = 16, 4, 256, 4
GEOM = gf.FoldGeometry(fold=SRC // DST, page_tokens=PAGE, interleave=IL)
# A layer's latent (256 x 128 u32), packed rotary (32 x 128 u32) and
# SEQ_ALONG_LANE indexer (33 x 4 x 256 u8) pages.
_POOLS = (
    ("latent", (PAGE, 128), np.uint32, gf.TOKEN_MAJOR),
    ("rotary", (PAGE // 8, 128), np.uint32, gf.TOKEN_MAJOR),
    ("index", (33, 4, PAGE), np.uint8, gf.TOKEN_MINOR),
)


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("glm_dcp_fold_check", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pages(rng, pages):
    return {
        role: rng.integers(0, np.iinfo(dtype).max, (pages, *shape), dtype=dtype)
        for role, shape, dtype, _ in _POOLS
    }


def _digest_fields(pages_by_role, page_ids):
    """The ``digests`` and ``role_digests`` fields the connector logs: per
    chunk over every pool in order, and over each role's pools."""
    kinds = {role: kind for role, _, _, kind in _POOLS}

    def encode(roles):
        rows = np.stack(
            [
                gf.chunk_digests_reference(
                    [pages_by_role[r][p] for r in roles],
                    [kinds[r] for r in roles],
                    GEOM,
                )
                for p in page_ids
            ]
        ).astype("<u4")
        return base64.b64encode(rows.tobytes()).decode()

    roles = [role for role, *_ in _POOLS]
    return encode(roles), {role: encode([role]) for role in roles}


def _line(**record):
    record["event"] = "glm_dcp_fold_digest"
    return "INFO 12-03 [tpu_connector.py:9200] " + json.dumps(record, sort_keys=True)


def _logs(tmp_path, *, num_tokens, corrupt=None):
    """Prefill and decode logs of one checked load: every producer rank's
    source pages, and every decode rank's pages folded by the reference."""
    rng = np.random.default_rng(7)
    src_pages = -(-num_tokens // (SRC * PAGE))
    src = {r: _pages(rng, src_pages) for r in range(SRC)}
    prefill = []
    for r, pages in src.items():
        digests, roles = _digest_fields(pages, range(src_pages))
        prefill.append(
            _line(
                role="src",
                req_id="src-req",
                tp_rank=r,
                dcp_rank=r,
                num_tokens=num_tokens,
                ordinals=list(range(src_pages)),
                digests=digests,
                role_digests=roles,
            )
        )
    decode = []
    for d in range(DST):
        folded = {}
        for role, _, _, kind in _POOLS:
            out = []
            for j in range(src_pages):
                landing = np.stack(
                    [src[d + DST * q][role][j] for q in range(GEOM.fold)]
                )
                out.append(gf.fold_pages_reference(landing, kind, GEOM))
            folded[role] = np.concatenate(out)
        if corrupt is not None and corrupt[0] == d:
            corrupt[1](folded)
        ordinals = list(range(GEOM.fold * src_pages))
        digests, roles = _digest_fields(folded, ordinals)
        for lane in range(SRC // DST):
            decode.append(
                _line(
                    role="dst",
                    req_id="src-req",
                    tp_rank=d + DST * lane,
                    dcp_rank=d,
                    num_tokens=-1,
                    ordinals=ordinals,
                    digests=digests,
                    role_digests=roles,
                )
            )
    p, dcd = tmp_path / "prefill.log", tmp_path / "decode.log"
    p.write_text("\n".join(prefill) + "\n")
    dcd.write_text("\n".join(decode) + "\n")
    return str(p), str(dcd)


def _run(checker, paths):
    prefill, decode = paths
    summary = checker.check(
        checker.records([prefill]),
        checker.records([decode]),
        src_dcp=SRC,
        dst_dcp=DST,
        page=PAGE,
        interleave=IL,
    )
    return summary, checker.passed(summary)


def test_a_folded_load_passes_on_every_role(checker, tmp_path):
    num_tokens = SRC * PAGE + 5 * SRC * IL + 3
    summary, ok = _run(checker, _logs(tmp_path, num_tokens=num_tokens))
    assert ok, summary
    assert summary["totals"]["loads_checked"] == 1
    assert summary["totals"]["dst_records"] == SRC
    for name in ("all", "latent", "rotary", "index"):
        counts = summary["by_set"][name]
        assert counts.get("chunks_mismatched", 0) == 0
        # Every whole chunk below num_tokens, once on each of the 16 ranks.
        assert counts["chunks_compared"] == (num_tokens // (IL * DST)) * SRC
        assert counts["chunks_past_prompt"] > 0


@pytest.mark.parametrize("role", ["latent", "rotary", "index"])
def test_a_wrong_byte_is_caught_in_its_role(checker, tmp_path, role):
    def flip(folded):
        # Decode rank 1, folded page 2, its first token.
        page = folded[role][2]
        if role == "index":
            page[0, 0, 0] ^= np.uint8(1)
        else:
            page.reshape(-1)[0] ^= page.dtype.type(1)

    summary, ok = _run(
        checker, _logs(tmp_path, num_tokens=2 * SRC * PAGE, corrupt=(1, flip))
    )
    assert not ok
    sets = {bad["set"] for bad in summary["bad_loads"]}
    assert sets == {"all", role}
    assert {bad["dcp_rank"] for bad in summary["bad_loads"]} == {1}


def test_two_tokens_swapped_in_a_chunk_are_caught(checker, tmp_path):
    def swap(folded):
        page = folded["index"][0]
        page[..., [0, 1]] = page[..., [1, 0]]

    summary, ok = _run(
        checker, _logs(tmp_path, num_tokens=2 * SRC * PAGE, corrupt=(0, swap))
    )
    assert not ok
    assert {bad["set"] for bad in summary["bad_loads"]} == {"all", "index"}


def test_nothing_compared_does_not_pass(checker, tmp_path):
    prefill, decode = _logs(tmp_path, num_tokens=SRC * PAGE)
    summary = checker.check(
        checker.records([prefill]),
        iter(()),
        src_dcp=SRC,
        dst_dcp=DST,
        page=PAGE,
        interleave=IL,
    )
    assert not checker.passed(summary)


def test_the_mapping_is_the_dcp_cache_rule_on_both_legs(checker):
    """Every position's decode (rank, page, chunk) maps to its producer
    (rank, page, chunk) under each leg's own DCP ownership rule."""
    chunks = PAGE // IL
    for pos in range(3 * SRC * PAGE):
        d, o, slot = gf.dcp_owner(pos, dcp=DST, page_tokens=PAGE, interleave=IL)
        r, j, src_slot = gf.dcp_owner(pos, dcp=SRC, page_tokens=PAGE, interleave=IL)
        assert slot % IL == src_slot % IL
        assert checker.source_chunk(
            dcp_rank=d,
            page=o,
            chunk=slot // IL,
            src_dcp=SRC,
            dst_dcp=DST,
            chunks=chunks,
        ) == (r, j, src_slot // IL)
