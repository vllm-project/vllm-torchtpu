# SPDX-License-Identifier: Apache-2.0
"""TPU_RAIDEN_CONSUMER_FINE_PREFIX: fine local prefix hits on a GLM DCP identity
decode, block-aligned hits for requests still loading from the producer."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import vllm_torchtpu as vt

B = 1024 * 16  # logical block: block_size x dcp
H = 256  # prefix_match_unit


def _cfg(connector="TPURaidenConnector", role="kv_consumer", children=None):
    extra = {"connectors": children} if children is not None else {}
    return SimpleNamespace(
        kv_connector=connector,
        kv_role=role,
        is_kv_consumer=role in ("kv_consumer", "kv_both"),
        is_kv_producer=role in ("kv_producer", "kv_both"),
        kv_connector_extra_config=extra,
    )


@pytest.fixture
def identity_env():
    with (
        patch.object(vt.envs, "use_raiden_glm_admission", return_value=True),
        patch.object(vt.envs, "TPU_RAIDEN_GLM_DCP_IDENTITY", True, create=True),
    ):
        yield


@pytest.mark.parametrize("flag,expected", [(False, False), (True, True)])
def test_plain_consumer_fine_hashes_only_behind_flag(identity_env, flag, expected):
    with patch.object(vt.envs, "TPU_RAIDEN_CONSUMER_FINE_PREFIX", flag, create=True):
        assert vt._fine_prefix_hashes_safe(_cfg()) is expected


def test_multi_consumer_with_offload_child(identity_env):
    cfg = _cfg(
        "TPUMultiConnector",
        "kv_both",
        children=[
            {"kv_connector": "TPURaidenConnector", "kv_role": "kv_consumer"},
            {"kv_connector": "TPURaidenOffloadingConnector", "kv_role": "kv_both"},
        ],
    )
    with patch.object(vt.envs, "TPU_RAIDEN_CONSUMER_FINE_PREFIX", True, create=True):
        assert vt._is_raiden_glm_dcp_identity_consumer(cfg)
        assert vt._fine_prefix_hashes_safe(cfg)


def test_producer_unchanged_and_foreign_connector_refused(identity_env):
    with patch.object(vt.envs, "TPU_RAIDEN_CONSUMER_FINE_PREFIX", True, create=True):
        assert not vt._is_raiden_glm_dcp_identity_consumer(_cfg(role="kv_producer"))
        assert vt._fine_prefix_hashes_safe(_cfg(role="kv_producer"))
        assert not vt._fine_prefix_hashes_safe(_cfg("NixlConnector"))


def test_no_identity_no_fine_consumer():
    with (
        patch.object(vt.envs, "use_raiden_glm_admission", return_value=True),
        patch.object(vt.envs, "TPU_RAIDEN_GLM_DCP_IDENTITY", False, create=True),
        patch.object(vt.envs, "TPU_RAIDEN_CONSUMER_FINE_PREFIX", True, create=True),
    ):
        assert not vt._fine_prefix_hashes_safe(_cfg())


@pytest.mark.parametrize(
    "full_blocks,partial_units",
    [(0, 0), (1, 0), (3, 0), (3, 5), (3, 63), (2, 1)],
)
def test_alignment_matches_coarse_lookup(full_blocks, partial_units):
    # What the fine lookup returns: whole blocks + partial units - one unit (MTP).
    raw = full_blocks * B + partial_units * H
    fine = max(0, raw - H) if raw else 0
    # What the block-hash lookup returned: whole blocks - one block (MTP).
    coarse = max(0, (full_blocks - 1) * B) if full_blocks else 0
    got = vt._block_aligned_remote_hit(fine, B, H, drops_eagle=True)
    assert got == coarse
    assert got % B == 0


def test_alignment_without_eagle_is_floor():
    assert vt._block_aligned_remote_hit(3 * B + 700, B, H, drops_eagle=False) == 3 * B
    assert vt._block_aligned_remote_hit(0, B, H, drops_eagle=False) == 0


@pytest.mark.parametrize(
    "params,pending",
    [
        (None, False),
        ({}, False),
        ({"uuid": 7, "src_controller_address": "h:1"}, True),
        ({"uuid": 7, "src_controller_address": "h:1", "_remote_kv_processed": True}, False),
        ({"do_remote_decode": True}, False),
    ],
)
def test_remote_load_pending(params, pending):
    assert vt._remote_load_pending(SimpleNamespace(kv_transfer_params=params)) is pending


def _run_wrapper(num_local, params, n_blocks):
    from vllm.v1.core.sched.scheduler import Scheduler

    blocks = SimpleNamespace(blocks=(list(range(n_blocks)),))

    def stub(self, request, max_cache_hit_length=None):
        return blocks, num_local, 0, False

    coordinator = SimpleNamespace(
        enable_partial_hash_hits=True,
        block_size=1024,
        dcp_world_size=16,
        hash_block_size=H,
        drop_eagle_group_ids={0},
    )
    created = {}

    def create(groups):
        created["groups"] = groups
        return SimpleNamespace(blocks=groups)

    fake = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(coordinator=coordinator, create_kv_cache_blocks=create)
    )
    with (
        patch.object(Scheduler, "_get_local_prefix_cache_hit", stub),
        patch.object(vt.envs, "TPU_RAIDEN_CONSUMER_FINE_PREFIX", True, create=True),
    ):
        if hasattr(Scheduler, "_tpu_raiden_consumer_aligned_hits"):
            delattr(Scheduler, "_tpu_raiden_consumer_aligned_hits")
        vt._patch_raiden_consumer_remote_hits_block_aligned()
        out = Scheduler._get_local_prefix_cache_hit(
            fake, SimpleNamespace(kv_transfer_params=params)
        )
        del Scheduler._tpu_raiden_consumer_aligned_hits
    return out, created


def test_wrapper_aligns_pending_producer_load():
    # 3 whole blocks + 5 units cached, minus one unit for MTP: fine hit.
    fine = 3 * B + 5 * H - H
    (blocks, num, _, _), created = _run_wrapper(
        fine, {"uuid": 1, "src_controller_address": "h:1"}, n_blocks=4
    )
    assert num == 2 * B  # what the block-hash lookup returned (3 blocks - 1)
    assert [len(g) for g in created["groups"]] == [2]


def test_wrapper_keeps_fine_hit_for_local_prefill():
    fine = 3 * B + 5 * H - H
    (blocks, num, _, _), created = _run_wrapper(fine, None, n_blocks=4)
    assert num == fine
    assert not created
