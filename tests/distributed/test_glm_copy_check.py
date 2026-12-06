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
"""The GLM copy check (raiden/glm_copy_check.py) and its offline checker
(scripts/glm_copy_check_digests.py) on GLM-5.2's DCP16 pool formats."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_copy_check as gcc
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

from .raiden_test_utils import FakeTensor
from .test_glm_dcp_spans import _dcp_owner_slots

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "glm_copy_check_digests.py"
PAGE, DCP, IL = 256, 16, 4
# A layer's latent (256 x 128 u32), packed rotary (32 x 128 u32) and
# SEQ_ALONG_LANE indexer (33 x 4 x 256 u8) pages, as the split seed admits.
_FORMS = {
    "latent": ((PAGE, 128), np.uint32, gcc.TOKEN_MAJOR),
    "rotary": ((PAGE // 8, 128), np.uint32, gcc.TOKEN_MAJOR),
    "index": ((33, 4, PAGE), np.uint8, gcc.TOKEN_MINOR),
}


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("glm_copy_check_digests", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _NpPool(FakeTensor):
    """A pool whose blocks live in a numpy array."""

    def __init__(self, data):
        super().__init__(
            data.shape, data.itemsize, dtype=f"torch.{np.dtype(data.dtype).name}"
        )
        self.data = data


def _np_digest(pools, forms, page_tokens, block_ids):
    return np.stack(
        [
            gcc.token_digests_reference(
                [pool.data[b] for pool in pools],
                [form.kind for form in forms],
                page_tokens,
            )
            for b in block_ids
        ]
    )


def _manifest(rng, blocks, layers=2):
    named = {}
    for idx in range(layers):
        named[f"model.layers.{idx}.self_attn.mla_attn"] = tuple(
            _NpPool(rng.integers(0, 2**32 - 1, (blocks, *shape), dtype=np.uint32))
            for shape, _, _ in (_FORMS["latent"], _FORMS["rotary"])
        )
    named["model.layers.0.self_attn.indexer"] = _NpPool(
        rng.integers(0, 255, (blocks, *_FORMS["index"][0]), dtype=np.uint8)
    )
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=named,
        raw_tensors=(),
        block_size_tokens=PAGE,
        indexer_seq_along_lane=True,
    )


def _check(manifest, tp_rank, lines, every=1, limit=200):
    return gcc.CopyCheck(
        manifest=manifest,
        page_tokens=PAGE,
        indexer_seq_along_lane=True,
        tp_rank=tp_rank,
        dcp_size=DCP,
        interleave=IL,
        every=every,
        limit=limit,
        log=lines.append,
        digest=_np_digest,
    )


def _copy(src_manifest, dst_manifest, src_blocks, dst_blocks):
    """The identity transfer: each source page's bytes into its landing block."""
    for src_pool, dst_pool in zip(src_manifest.storages, dst_manifest.storages):
        for s, d in zip(src_blocks, dst_blocks):
            dst_pool.data[d] = src_pool.data[s]


def test_jax_digests_equal_the_reference():
    jnp = pytest.importorskip("jax.numpy")
    rng = np.random.default_rng(0)
    pages = [
        rng.integers(0, np.iinfo(dtype).max, (3, *shape), dtype=dtype)
        for shape, dtype, _ in _FORMS.values()
    ]
    kinds = [kind for _, _, kind in _FORMS.values()]
    got = np.asarray(
        gcc.token_digests_jax([jnp.asarray(p) for p in pages], kinds, PAGE)
    )
    want = np.stack(
        [
            gcc.token_digests_reference([p[b] for p in pages], kinds, PAGE)
            for b in range(3)
        ]
    )
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("role", list(_FORMS))
def test_a_changed_byte_moves_only_its_token(role):
    shape, dtype, kind = _FORMS[role]
    rng = np.random.default_rng(1)
    page = rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype)
    base = gcc.token_digests_reference([page], [kind], PAGE)
    raw = page.copy().view(np.uint8)
    token = 77
    if kind == gcc.TOKEN_MAJOR:
        raw.reshape(PAGE, -1)[token, 5] ^= 1
    else:
        raw.reshape(-1, PAGE)[5, token] ^= 1
    changed = gcc.token_digests_reference([raw.view(dtype)], [kind], PAGE)
    assert np.flatnonzero(changed != base).tolist() == [token]


def test_swapped_token_rows_change_both_tokens():
    shape, dtype, kind = _FORMS["latent"]
    rng = np.random.default_rng(2)
    page = rng.integers(0, 2**32 - 1, shape, dtype=dtype)
    swapped = page.copy()
    swapped[[3, 9]] = swapped[[9, 3]]
    base = gcc.token_digests_reference([page], [kind], PAGE)
    got = gcc.token_digests_reference([swapped], [kind], PAGE)
    assert np.flatnonzero(got != base).tolist() == [3, 9]


def test_check_pools_by_role_and_kind():
    manifest = _manifest(np.random.default_rng(3), blocks=4)
    pools = gcc.check_pools(manifest, PAGE, indexer_seq_along_lane=True)
    assert {role: len(p) for role, p in pools.items()} == {
        "latent": 2,
        "rotary": 2,
        "index": 1,
    }
    assert {role: p[0][1].kind for role, p in pools.items()} == {
        role: kind for role, (_, _, kind) in _FORMS.items()
    }
    assert pools["rotary"][0][1].page_shape == (32, 128)


def test_positions_follow_the_dcp_cache_writer(checker):
    num_tokens = 2 * PAGE * DCP + 3 * IL * DCP + 5
    num_pages = -(-num_tokens // (PAGE * DCP))
    owners = _dcp_owner_slots(
        num_tokens, PAGE, DCP, IL, list(range(num_pages)), num_pages
    )
    for rank, (page, slot) in enumerate(owners):
        mine = np.flatnonzero(page < num_pages)
        assert mine.size
        table = np.stack(
            [
                checker.positions(
                    page=o, dcp_rank=rank, dcp_size=DCP, interleave=IL, page_tokens=PAGE
                )
                for o in range(num_pages)
            ]
        )
        np.testing.assert_array_equal(table[page[mine], slot[mine]], mine)


def _write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text(
        "".join(f"INFO 12-03 [tpu_connector.py:1] {line}\n" for line in lines)
    )
    return str(path)


# Three pages a rank; the last cycle ends on rank 5's slot 253, so rank 5's
# slots 254 and 255 of page 2 lie past the prompt and rank 0 has none.
NUM_TOKENS = 3 * PAGE * DCP - DCP * IL + 5 * IL + 2


def _identity_run(*, skip_pages=0, corrupt=None, ranks=(0, 5)):
    """Producer and decode records of one request copied under the identity;
    ``corrupt`` = (role, slot) flips a byte of that slot of rank 5's last
    landed page in the role's first pool."""
    pages = -(-NUM_TOKENS // (PAGE * DCP))
    prefill_lines, decode_lines = [], []
    for rank in ranks:
        src = _manifest(np.random.default_rng(10 + rank), blocks=8)
        dst = _manifest(np.random.default_rng(20 + rank), blocks=8)
        src_blocks = [6, 2, 4][:pages]
        dst_blocks = [1, 7, 3][:pages]
        _copy(src, dst, src_blocks[skip_pages:], dst_blocks[skip_pages:])
        if corrupt is not None and rank == 5:
            role, slot = corrupt
            pool = gcc.check_pools(dst, PAGE, indexer_seq_along_lane=True)[role][0][0]
            raw = pool.data[dst_blocks[-1]].view(np.uint8)
            if _FORMS[role][2] == gcc.TOKEN_MINOR:
                raw.reshape(-1, PAGE)[0, slot] ^= 0x10
            else:
                raw.reshape(PAGE, -1)[slot, 0] ^= 0x10
        _check(src, rank, prefill_lines).record(
            "src", "cmpl-abc-0", NUM_TOKENS, list(range(pages)), src_blocks
        )
        _check(dst, rank, decode_lines).record(
            "dst",
            "cmpl-abc-0",
            NUM_TOKENS,
            list(range(skip_pages, pages)),
            dst_blocks[skip_pages:],
            dst_req_id="cmpl-abc-0-d",
        )
    return prefill_lines, decode_lines


def _summary(checker, tmp_path, prefill, decode):
    return checker.check(
        checker.records([_write(tmp_path, "p.log", prefill)]),
        checker.records([_write(tmp_path, "d.log", decode)]),
    )


def test_checker_passes_an_identity_copy(checker, tmp_path):
    summary = _summary(checker, tmp_path, *_identity_run())
    assert checker.passed(summary), summary
    assert summary["totals"]["loads_checked"] == 1
    assert summary["totals"]["dst_records"] == 2
    for role in gcc.ROLES:
        assert summary["by_role"][role] == {
            "tokens_compared": 2 * 3 * PAGE - 2,
            "tokens_mismatched": 0,
            "tokens_past_prompt": 2,
            "tokens_past_prompt_equal": 2,
        }


def test_checker_passes_a_load_that_skipped_a_local_prefix(checker, tmp_path):
    summary = _summary(checker, tmp_path, *_identity_run(skip_pages=1))
    assert checker.passed(summary), summary
    for role in gcc.ROLES:
        assert summary["by_role"][role]["tokens_compared"] == 2 * 2 * PAGE - 2


@pytest.mark.parametrize("role", gcc.ROLES)
def test_checker_names_a_changed_token(checker, tmp_path, role):
    # Rank 5's slot 8 of page 2: chunk 2, offset 0.
    summary = _summary(checker, tmp_path, *_identity_run(corrupt=(role, 8)))
    assert not checker.passed(summary)
    (bad,) = summary["bad_records"]
    want = 2 * PAGE * DCP + 2 * IL * DCP + 5 * IL
    assert (bad["role"], bad["tp_rank"], bad["first_positions"]) == (role, 5, [want])
    assert summary["by_role"][role]["tokens_mismatched"] == 1


def test_checker_counts_past_prompt_tokens_apart(checker, tmp_path):
    summary = _summary(checker, tmp_path, *_identity_run(corrupt=("latent", PAGE - 1)))
    assert checker.passed(summary), summary
    counts = summary["by_role"]["latent"]
    assert (counts["tokens_past_prompt"], counts["tokens_past_prompt_equal"]) == (2, 1)


def test_checker_fails_without_a_role_or_on_pool_counts(checker, tmp_path):
    prefill, decode = _identity_run(ranks=(0,))
    rec = json.loads(decode[0])
    del rec["digests"]["index"]
    summary = _summary(checker, tmp_path, prefill, [json.dumps(rec)])
    assert not checker.passed(summary)
    rec = json.loads(decode[0])
    rec["pools"]["latent"] += 1
    summary = _summary(checker, tmp_path, prefill, [json.dumps(rec)])
    assert not checker.passed(summary)
    assert summary["totals"]["pool_count_mismatches"] == 1


def test_record_picks_by_request_id_once_and_up_to_the_limit():
    manifest = _manifest(np.random.default_rng(4), blocks=4)
    lines = []
    check = _check(manifest, 3, lines, every=4, limit=2)
    ids = [f"cmpl-{i}" for i in range(40)]
    picked = [i for i in ids if gcc.selected(i, 4)]
    assert 2 < len(picked) < len(ids)
    for req_id in ids:
        check.record("src", req_id, PAGE * DCP, [0], [1])
    check.record("src", picked[0], PAGE * DCP, [0], [1])
    assert [json.loads(line)["req_id"] for line in lines] == picked[:2]
    rec = json.loads(lines[0])
    assert (rec["tp_rank"], rec["dcp_rank"], rec["pools"]) == (
        3,
        3,
        {"latent": 2, "rotary": 2, "index": 1},
    )
    with pytest.raises(ValueError, match="ordinals"):
        _check(manifest, 3, []).record("src", "cmpl-x", PAGE, [0, 1], [1])


def test_switches_stay_out_of_envs_and_the_compile_env(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    assert gcc.check_every() == 0
    before = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("TPU_RAIDEN_GLM_COPY_CHECK", "8")
    monkeypatch.setenv("TPU_RAIDEN_GLM_COPY_CHECK_MAX", "50")
    assert (gcc.check_every(), gcc.check_max()) == (8, 50)
    assert "TPU_RAIDEN_GLM_COPY_CHECK" not in envs.environment_variables
    assert "TPU_RAIDEN_GLM_COPY_CHECK_MAX" not in envs.environment_variables
    assert tpu_compiler._tpu_compile_env_factors() == before


def _worker_stub(**kwargs):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPURaidenConnectorWorker,
    )

    stub = SimpleNamespace(**kwargs)
    for name in ("_new_glm_copy_check", "_glm_copy_check_landed"):
        setattr(stub, name, getattr(TPURaidenConnectorWorker, name).__get__(stub))
    return stub


def _glm_env(monkeypatch, identity):
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_ADMISSION", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "1" if identity else "0")


def _vllm_config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=PAGE),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=DCP, cp_kv_cache_interleave_size=IL
        ),
    )


def _runner(layer_names, draft_layer_names=None):
    """A runner stand-in: its cache config's layers and, when given, an
    MTP drafter's attention layers."""
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    drafter = None
    if draft_layer_names is not None:
        drafter = object.__new__(Eagle3Proposer)
        drafter._draft_attn_layer_names = set(draft_layer_names)
    return SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=list(layer_names))]
        ),
        drafter=drafter,
    )


_LAYERS = (
    "model.layers.0.self_attn.mla_attn",
    "model.layers.1.self_attn.mla_attn",
    "model.layers.0.self_attn.indexer",
)


def test_connector_builds_the_check_only_when_on_and_under_identity(monkeypatch):
    manifest = _manifest(np.random.default_rng(5), blocks=4)
    stub = _worker_stub(vllm_config=_vllm_config(), tp_rank=7)
    runner = _runner(_LAYERS)
    _glm_env(monkeypatch, identity=True)
    monkeypatch.delenv("TPU_RAIDEN_GLM_COPY_CHECK", raising=False)
    assert stub._new_glm_copy_check(manifest, runner) is None
    monkeypatch.setenv("TPU_RAIDEN_GLM_COPY_CHECK", "1")
    check = stub._new_glm_copy_check(manifest, runner)
    assert (check.tp_rank, check.dcp_size, check.interleave, check.every) == (
        7,
        DCP,
        IL,
        1,
    )
    assert check.coverage == {
        "read": 3,
        "expected": 3,
        "draft_read": 0,
        "draft_expected": 0,
    }
    _glm_env(monkeypatch, identity=False)
    with pytest.raises(ValueError, match="TPU_RAIDEN_GLM_DCP_IDENTITY"):
        stub._new_glm_copy_check(manifest, runner)


def test_connector_check_covers_the_draft_layer_pool(monkeypatch):
    # The MTP draft layer (model.layers.1 here) is the drafter's: a record
    # reads its pool, and a manifest without it reads short.
    manifest = _manifest(np.random.default_rng(7), blocks=4)
    stub = _worker_stub(vllm_config=_vllm_config(), tp_rank=0)
    _glm_env(monkeypatch, identity=True)
    monkeypatch.setenv("TPU_RAIDEN_GLM_COPY_CHECK", "1")
    draft = ["model.layers.1.self_attn.mla_attn"]
    check = stub._new_glm_copy_check(manifest, _runner(_LAYERS, draft))
    assert check.coverage == {
        "read": 3,
        "expected": 3,
        "draft_read": 1,
        "draft_expected": 1,
    }
    missing = ["mtp.layers.0.self_attn.mla_attn"]
    short = stub._new_glm_copy_check(
        manifest, _runner(_LAYERS + tuple(missing), missing)
    )
    assert short.coverage == {
        "read": 3,
        "expected": 4,
        "draft_read": 0,
        "draft_expected": 1,
    }


def test_records_carry_coverage_and_the_checker_fails_short_ones(checker, tmp_path):
    prefill, decode = _identity_run(ranks=(0,))
    rec = json.loads(decode[0])
    assert rec["coverage"] == {
        "read": 3,
        "expected": 3,
        "draft_read": 0,
        "draft_expected": 0,
    }
    summary = _summary(checker, tmp_path, prefill, decode)
    assert checker.passed(summary), summary
    assert summary["coverage"] == {"dst": ["3/3 draft 0/0"], "src": ["3/3 draft 0/0"]}
    rec["coverage"].update(draft_read=0, draft_expected=1)
    summary = _summary(checker, tmp_path, prefill, [json.dumps(rec)])
    assert not checker.passed(summary)
    assert summary["totals"]["coverage_short"] == 1


def test_connector_landed_pages_start_after_the_skipped_prefix():
    manifest = _manifest(np.random.default_rng(6), blocks=8)
    lines = []
    meta = SimpleNamespace(
        source_req_id="cmpl-src", num_tokens=4 * PAGE * DCP, skip_tokens=PAGE * DCP
    )
    stub = _worker_stub(
        _glm_copy_check=_check(manifest, 2, lines),
        _stage3_submitted_load_metas={"cmpl-dst": meta},
        _load_block_ids={"cmpl-dst": [5, 6, 7]},
    )
    stub._glm_copy_check_landed("cmpl-dst")
    stub._glm_copy_check_landed("cmpl-unknown")
    (line,) = lines
    rec = json.loads(line)
    assert (rec["side"], rec["req_id"], rec["dst_req_id"], rec["ordinals"]) == (
        "dst",
        "cmpl-src",
        "cmpl-dst",
        [1, 2, 3],
    )
