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
"""A PP identity unit admits its staging pool and registers only after its exchange."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_exchange as pex
from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_producer as ppp
from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_staging as pst

from .test_glm_pp_identity_connector import (
    _J83_FINGERPRINT,
    _J83_VERSIONS,
    _layout_getter,
    _pp_producer,
    _pp_worker,
)
from .test_tpu_connector import _MOD, _FakeRaidenControllerFacade, _FakeRaidenEngine

_GLM52 = SimpleNamespace(
    num_hidden_layers=78,
    num_nextn_predict_layers=1,
    index_topk_freq=4,
    index_skip_topk_offset=3,
    index_head_dim=128,
)
_STAGE_BLOCKS = 10
_STAGING_BLOCKS = 4


def _env(**extra):
    values = dict(
        TPU_USE_RAIDEN_KV_CACHE_MANAGER=True,
        TPU_RAIDEN_GLM_ADMISSION=True,
        TPU_RAIDEN_GLM_DCP_IDENTITY=True,
        TPU_RAIDEN_GLM_PP_IDENTITY=True,
        TPU_KV_RESHARD_TRANSPORT="raiden",
        TPU_RAIDEN_TRANSFER_PARALLELISM=8,
        TPU_RAIDEN_POOL_TAGS_PER_LAYER=False,
        TPU_RAIDEN_DST_SHARDS=8,
        TPU_RAIDEN_GLM_PP_IDENTITY_STAGING_BLOCKS=_STAGING_BLOCKS,
        TPU_RAIDEN_GLM_PP_IDENTITY_CHUNK_PAGES=2,
        TPU_RAIDEN_GLM_PP_IDENTITY_HOST_EXCHANGE=True,
        TPU_RAIDEN_LAYOUT_FINGERPRINT_VERSIONS=_J83_VERSIONS,
    )
    values.update(extra)
    return [patch(f"{_MOD}.tpu_envs.{k}", v, create=True) for k, v in values.items()]


class _Patches:
    def __init__(self, patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.__enter__()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.__exit__(*exc)


def _stage3_caches():
    """Stage 3 of an 18/20/20/20 split: layers 58-77 plus the MTP layer 78."""
    kinds = pst.glm_decode_layer_kinds(_GLM52)
    caches = {}
    for name, kind in kinds.items():
        if pex.layer_index(name) < 58:
            continue
        if kind == pst.MLA:
            caches[name] = (
                torch.randint(0, 99, (_STAGE_BLOCKS, 256, 128), dtype=torch.int32),
                torch.randint(0, 99, (_STAGE_BLOCKS, 32, 128), dtype=torch.int32),
            )
        else:
            caches[name] = torch.randint(
                0, 99, (_STAGE_BLOCKS, 33, 4, 256), dtype=torch.uint8
            )
    return caches


@pytest.fixture
def admitted(monkeypatch):
    """A stage-3, DCP-rank-1 worker (unit 7) admitted under PP identity."""
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "18,20,20,20")
    worker = _pp_worker(tp_rank=1)
    worker.vllm_config.model_config.hf_text_config = _GLM52
    worker.named_kv_caches = _stage3_caches()
    captured = {}
    group = SimpleNamespace(rank_in_group=3, cpu_group=None)

    def register(*, engine, manifest, controller_address):
        captured["manifest"] = manifest
        return {}

    with _Patches(
        _env()
        + [
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
            patch.object(worker, "_raiden_stage3_enabled", return_value=True),
            patch.object(worker, "_maybe_host_reshard_store"),
            patch(f"{_MOD}._resolved_reshard_controller_address", return_value="p:1"),
            patch.object(worker, "_raiden_glm_admission_topology", return_value="t"),
            patch.object(
                worker,
                "_construct_raiden_transfer_engine",
                side_effect=lambda storages, num_slots: _FakeRaidenEngine(),
            ),
            patch.object(worker, "_register_raiden_pools", return_value={}),
            patch.object(
                worker, "_register_raiden_stage3_work_unit", side_effect=register
            ),
        ]
    ):
        worker._admit_raiden_glm_kv_cache(
            SimpleNamespace(kv_cache_raw_tensors=(), kv_cache_config=None)
        )
        yield worker, captured["manifest"], group


def test_admission_registers_every_decode_cache_from_staging(admitted):
    worker, manifest, _ = admitted
    unit = worker._pp_identity_unit
    assert (unit.unit, unit.stage, unit.stage_rank) == (7, 3, 1)
    # j-83aa632f's decode admitted 79 / 79 / 22 pools.
    assert manifest.tag_counts() == {"mla.nope": 79, "mla.rope": 79, "dsa.idx": 22}
    names = [p.layer_name for p in manifest.pools_of_class("mla.nope")]
    assert names == sorted(names) and "model.layers.78.self_attn.attn" in names
    staging_ids = {
        id(t)
        for c in unit.staging.values()
        for t in (c if isinstance(c, tuple) else (c,))
    }
    assert {id(t) for t in manifest.storages} == staging_ids
    assert all(t.shape[0] == _STAGING_BLOCKS for t in manifest.storages)
    assert [len(m) for m in unit.plan.mla] == [18, 20, 20, 21]
    assert unit.plan.mla[3][-1] == "model.layers.78.self_attn.attn"


def test_staging_fingerprint_matches_the_j83_decode(admitted):
    worker, manifest, _ = admitted
    with (
        _Patches(_env()),
        patch.object(rlf, "_default_layout_getter", _layout_getter),
    ):
        fingerprint, payload, page_tokens = worker._measure_stage3_layout(manifest)
    assert page_tokens == 256
    assert fingerprint == _J83_FINGERPRINT
    assert payload["libtpu"] == "0.0.47"


class _Wave:
    def __init__(self, forwards):
        self.burst_open = True
        self.forwards = forwards
        self.scheduled = []

    def schedule_after_forward(self, forward, fn):
        self.scheduled.append((forward, fn))


def _send(req_id="req", uuid=7, num_tokens=5000):
    metadata = TPUConnectorMetadata()
    # 5000 tokens: ten 512-token stage blocks, three 2048-token decode pages.
    metadata.reqs_to_send[req_id] = SimpleNamespace(
        uuid=uuid,
        local_block_ids=list(range(_STAGE_BLOCKS)),
        num_tokens=num_tokens,
        expiration_time=1e20,
        registered_ahead=True,
    )
    return metadata


def _ready(worker, group):
    worker._stage3_row_geometry = worker._measure_glm_tag_geometry(
        worker._raiden_manifest
    )
    worker._raiden_transfer_engine = _FakeRaidenEngine()
    worker._raiden_controller_facade = facade = _FakeRaidenControllerFacade()
    worker._raiden_controller_address = "prefill.test:27000"
    worker._raiden_work_unit = SimpleNamespace(rank=7)
    unit = worker._pp_identity_unit
    unit.exchange = lambda stacks, index: pex.host_repack(unit.plan, stacks, index)
    syncs = []
    unit.sync = lambda: syncs.append(1)
    return facade, syncs


def test_registration_waits_for_the_lockstep_exchange(admitted):
    worker, _, group = admitted
    facade, syncs = _ready(worker, group)
    wave = _Wave(forwards=3)
    worker.runner = SimpleNamespace(_pp_wave=wave)
    patches = _env() + [
        patch("vllm.distributed.parallel_state.get_pp_group", return_value=group)
    ]
    with _Patches(patches):
        worker.process_send_load(_send())
        assert facade.register_request_blocks_calls == []
        worker._pp_identity_after_step()
        # Scheduled after the step's last forward; nothing registers before it runs.
        ((forward, fn),) = wave.scheduled
        assert forward == 2 and facade.register_request_blocks_calls == []
        worker._pp_identity_after_step()
        assert len(wave.scheduled) == 1 and facade.register_request_blocks_calls == []
        fn()
        assert facade.register_request_blocks_calls == [] and syncs == []
        worker._pp_identity_after_step()
    (call,) = facade.register_request_blocks_calls
    assert syncs == [1]
    lease = worker._pp_identity_unit.staging_blocks("req")
    assert call["block_ids"] == list(lease) and len(lease) == 3
    assert sorted(r.tag for r in call["pool_spans"]) == [
        "dsa.idx",
        "mla.nope",
        "mla.rope",
    ]
    for reg in call["pool_spans"]:
        assert [s.dst_unit_ordinal for s in reg.spans] == [7, 7, 7]
        assert [s.src_block_ordinal for s in reg.spans] == [0, 1, 2]
    # A replayed publish does not register twice.
    with _Patches(patches):
        worker.process_send_load(_send())
        worker._pp_identity_after_step()
    assert len(facade.register_request_blocks_calls) == 1


def test_staging_written_by_the_exchange_is_what_registers(admitted):
    worker, _, group = admitted
    _ready(worker, group)
    unit = worker._pp_identity_unit
    worker.runner = SimpleNamespace(_pp_wave=None)
    with _Patches(_env()):
        worker.process_send_load(_send())
        worker._pp_identity_after_step()
    lease = list(unit.staging_blocks("req"))
    # The fake exchange hands this stage's own slices back as every stage's,
    # so the MTP layer's staging pages are what pp_identity builds for unit 7.
    from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity as ppi

    name = "model.layers.78.self_attn.attn"
    blocks = list(range(_STAGE_BLOCKS))
    want = ppi.build_decode_rank_pages(
        worker.named_kv_caches[name][0][blocks],
        tag="mla.nope",
        num_tokens=5000,
        page_tokens=256,
        interleave=4,
        src_dcp=2,
        src_rank=1,
        dst_dcp=8,
        dst_rank=7,
    )
    got = unit.staging[name][0][lease]
    assert torch.equal(got, want)


def test_release_before_the_exchange_frees_after_it(admitted):
    worker, _, group = admitted
    facade, _ = _ready(worker, group)
    wave = _Wave(forwards=1)
    worker.runner = SimpleNamespace(_pp_wave=wave)
    unit = worker._pp_identity_unit
    with _Patches(_env()):
        worker.process_send_load(_send())
        worker._pp_identity_after_step()
        release = TPUConnectorMetadata()
        release.reqs_to_release["req"] = 7
        worker.process_send_load(release)
        assert unit.leases.free_blocks == _STAGING_BLOCKS
        ((_, fn),) = wave.scheduled
        fn()  # still joins the collective
        worker._pp_identity_after_step()
    assert facade.register_request_blocks_calls == []
    assert unit.leases.free_blocks == _STAGING_BLOCKS and unit.requests == ()


def test_finished_send_returns_the_lease(admitted):
    worker, _, group = admitted
    _ready(worker, group)
    unit = worker._pp_identity_unit
    worker.runner = SimpleNamespace(_pp_wave=None)
    with _Patches(_env()):
        worker.process_send_load(_send())
        worker._pp_identity_after_step()
        assert unit.leases.free_blocks == _STAGING_BLOCKS - 3
        worker._done_sending.add("req")
        worker.get_finished(set())
    assert unit.leases.free_blocks == _STAGING_BLOCKS


def _finish(producer, req_id, tokens=5000):
    req = SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=tokens,
        num_computed_tokens=tokens,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    blocks = list(range(100, 100 + -(-tokens // 512)))
    return producer.request_finished(req, blocks)


def test_scheduler_admits_only_what_staging_holds():
    patches = [
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY_STAGING_BLOCKS", 4),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=8),
    ]
    with _Patches(patches):
        producer = _pp_producer()
        assert _finish(producer, "a")[0]  # 3 of 4 blocks
        assert _finish(producer, "b") == (False, {})
        producer.update_connector_output(SimpleNamespace(finished_sending={"a"}))
        assert _finish(producer, "b")[0]


def test_unit_schedules_in_publish_order_and_skips_without_room():
    leases = pst.StagingLeases(3)
    calls = []
    plan = SimpleNamespace(page_tokens=256, dst_dcp=8, stage_dcp=2)
    unit = ppp.PPIdentityUnit(
        plan=plan,
        stage=0,
        stage_rank=0,
        stage_caches={},
        staging={},
        leases=leases,
        exchange=None,
        sync=lambda: None,
    )
    unit._exchange = lambda req: calls.append(req.req_id)
    unit.defer("a", 1, 100, [0], None)
    unit.defer("b", 2, 100, [0], None)
    unit.defer("a", 1, 100, [0], None)
    order = []
    assert unit.after_step(lambda fn: order.append(fn)) == 2
    for fn in order:
        fn()
    assert calls == ["a", "b"]
    assert unit.after_step(lambda fn: fn()) == 0
    with pytest.raises(ValueError, match="republished"):
        unit.defer("a", 9, 100, [0], None)


def test_staging_account():
    account = ppp.StagingAccount(5)
    assert account.admit("a", 3) and not account.admit("b", 3)
    assert account.admit("a", 2) and account.admit("b", 3)
    assert account.free_blocks == 0
    account.release("a")
    assert account.free_blocks == 2
    np.testing.assert_equal(account.num_blocks, 5)


def test_finish_before_the_exchange_lands_still_reports(admitted):
    worker, _, group = admitted
    facade, _ = _ready(worker, group)
    wave = _Wave(forwards=1)
    worker.runner = SimpleNamespace(_pp_wave=wave)
    unit = worker._pp_identity_unit
    with _Patches(_env()):
        worker.process_send_load(_send())
        worker._pp_identity_after_step()
        # The scheduler finishes the request while its exchange is still queued.
        worker.get_finished({"req"})
        assert "req" not in worker._stage3_registered_sends
        ((_, fn),) = wave.scheduled
        fn()
        worker._pp_identity_after_step()
        registration = worker._stage3_registered_sends["req"]
        assert not registration.finish_pending
        assert registration.expiration_time != float("inf")
        worker._stage3_send_outcomes["req"] = "done"
        done, _ = worker.get_finished(set())
    assert "req" in done
    assert unit.leases.free_blocks == _STAGING_BLOCKS and unit.requests == ()
    assert len(facade.register_request_blocks_calls) == 1


def test_finish_after_registration_still_arms_once(admitted):
    worker, _, group = admitted
    _ready(worker, group)
    worker.runner = SimpleNamespace(_pp_wave=None)
    with _Patches(_env()):
        worker.process_send_load(_send())
        worker._pp_identity_after_step()
        assert worker._stage3_registered_sends["req"].finish_pending
        worker._stage3_send_outcomes["req"] = "done"
        held, _ = worker.get_finished(set())
        assert "req" not in held
        done, _ = worker.get_finished({"req"})
    assert "req" in done


def _ahead_patches(staging_blocks):
    return [
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}._xclimb_glm_stage3_register_ahead_enabled", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", True),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY_STAGING_BLOCKS",
            staging_blocks,
        ),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=8),
    ]


def _ahead_request(req_id, prompt):
    req = SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=prompt,
        num_computed_tokens=prompt,
        max_tokens=1,
        resumable=False,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    return req


def _schedule(producer, req, blocks, computed, *, waited=False):
    """One step that completes the prompt from ``computed`` cached tokens."""
    if not waited:
        producer.update_state_after_alloc(req, SimpleNamespace(), 0)
    new = SimpleNamespace(
        req_id=req.request_id, block_ids=(blocks,), num_computed_tokens=computed
    )
    output = SimpleNamespace(
        scheduled_new_reqs=[new],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            resumed_req_ids=set(),
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={req.request_id: req.num_prompt_tokens - computed},
        preempted_req_ids=set(),
    )
    return producer.build_connector_meta(output)


# (prompt, prefix hit): HBM hits, a full hit, and tails that are not 2048-multiples.
_PREFIX_CASES = [
    (119_615, 119_552),  # long_reuse: 59 decode pages, a 830-token tail page
    (7_442, 7_168),  # CHAT after the needle probes
    (8_292, 8_291),  # every prompt token cached: the scheduler recomputes one
    (5_000, 0),  # cold, three pages with a 904-token tail
]


@pytest.mark.parametrize("host_tier", [False, True])
@pytest.mark.parametrize("prompt,hit", _PREFIX_CASES)
def test_prefix_hit_publishes_the_whole_prompt_and_frees_staging(
    prompt, hit, host_tier
):
    pages = -(-(prompt - 1) // 2048)
    blocks = list(range(1000, 1000 + -(-prompt // 512)))
    with _Patches(_ahead_patches(pages)):
        producer = _pp_producer()
        for turn in range(3):
            req = _ahead_request(f"r{turn}", prompt)
            if host_tier:
                # A Raiden host-tier hit allocates while WAITING_FOR_REMOTE_KVS and
                # schedules later, as a new request whose computed tokens include it.
                producer.update_state_after_alloc(req, SimpleNamespace(), hit)
            meta = _schedule(producer, req, blocks, hit, waited=host_tier)
            send = meta.reqs_to_send[req.request_id]
            assert send.num_tokens == prompt - 1
            assert list(send.local_block_ids) == blocks
            assert producer._pp_identity_account.free_blocks == 0
            delay, params = producer.request_finished(req, blocks)
            assert delay and params["uuid"] == send.uuid
            assert params["num_tokens"] == prompt - 1
            producer.build_connector_meta(None)
            # Staging holds exactly one request; the next turn needs this release.
            producer.update_connector_output(
                SimpleNamespace(finished_sending={req.request_id})
            )
            assert producer._pp_identity_account.free_blocks == pages
