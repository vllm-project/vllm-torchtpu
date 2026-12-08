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
"""A PP x DCP producer advertising itself as a TP = DCP identity producer."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

from .raiden_test_utils import FakeTensor
from .test_tpu_connector import _MOD, _make_raiden_scheduler, _make_raiden_worker

# j-83aa632f's decode leg: TP8 x DCP8, interleave 4, block 256.
_DST = dict(dst_dcp=8, dst_interleave=4, dst_shards=8)


def _pp_worker(*, tp_rank=1, pp=4, tp=2, dcp=2, interleave=4, dst_dcp=8, dst_il=4):
    worker = _make_raiden_worker(
        tp_rank=tp_rank, tp_size=tp, is_producer=True, pp_size=pp, block_size=256
    )
    parallel = worker.vllm_config.parallel_config
    parallel.pipeline_parallel_size = pp
    parallel.decode_context_parallel_size = dcp
    parallel.cp_kv_cache_interleave_size = interleave
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": dst_dcp,
        "destination_cp_kv_cache_interleave_size": dst_il,
    }
    return worker


def _topology(worker, *, pp_identity=True, dcp_rank=1, dst_shards=8):
    with (
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", pp_identity),
        patch(f"{_MOD}._raiden_dst_shards", return_value=dst_shards),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=dcp_rank),
    ):
        return worker._raiden_glm_admission_topology()


def test_pp_identity_topology_admits_the_j83_decode():
    assert _topology(_pp_worker()) == "pp4tp2dcp2_as_tp8_prefill"
    assert _topology(_pp_worker(tp_rank=0), dcp_rank=0) == "pp4tp2dcp2_as_tp8_prefill"


def test_identity_still_refuses_pp_without_the_flag():
    with pytest.raises(ValueError, match="no pipeline parallelism"):
        _topology(_pp_worker(), pp_identity=False)


@pytest.mark.parametrize(
    ("worker_kwargs", "topology_kwargs", "message"),
    [
        (dict(dst_dcp=4), dict(dst_shards=8), "TP = DCP = pipeline_parallel_size"),
        (dict(dst_dcp=16), dict(dst_shards=16), "TP = DCP = pipeline_parallel_size"),
        ({}, dict(dst_shards=16), "TP = DCP = pipeline_parallel_size"),
        (dict(dst_il=256), {}, "TP = DCP = pipeline_parallel_size"),
        (dict(dcp=1, tp=1, dst_dcp=4), dict(dst_shards=4), "TP ranks are"),
        (dict(tp=4, tp_rank=3), dict(dcp_rank=1), "TP ranks are"),
        ({}, dict(dcp_rank=0), "dcp_rank == tp_rank % dcp_size"),
    ],
)
def test_pp_identity_topology_fails_closed(worker_kwargs, topology_kwargs, message):
    with pytest.raises(ValueError, match=message):
        _topology(_pp_worker(**worker_kwargs), **topology_kwargs)


@pytest.mark.parametrize("per_layer", [True, False])
def test_pp_identity_pairs_by_class_tags(per_layer):
    worker = _pp_worker()
    with (
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", per_layer),
    ):
        worker._validate_stage3_transfer_parallelism(8)
    with (
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", False),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", False),
        pytest.raises(ValueError, match="pairs pools by layer"),
    ):
        worker._validate_stage3_transfer_parallelism(8)


def test_pp_identity_admission_fails_closed_until_staging_is_wired():
    worker = _pp_worker()
    runner = SimpleNamespace(kv_cache_raw_tensors=())
    with (
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", True),
        patch.object(worker, "_raiden_stage3_enabled", return_value=True),
        patch.object(worker, "_maybe_host_reshard_store"),
        patch(f"{_MOD}._resolved_reshard_controller_address", return_value="p:1"),
        patch.object(worker, "_raiden_glm_admission_topology", return_value="t"),
        pytest.raises(NotImplementedError, match="staging pool is not wired"),
    ):
        worker._admit_raiden_glm_kv_cache(runner)


def _pp_producer():
    producer = _make_raiden_scheduler(
        is_producer=True, block_size=256, tp_size=2, pp_size=4
    )
    parallel = producer.vllm_config.parallel_config
    parallel.pipeline_parallel_size = 4
    parallel.decode_context_parallel_size = 2
    parallel.cp_kv_cache_interleave_size = 4
    producer.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": 8,
        "destination_cp_kv_cache_interleave_size": 4,
    }
    return producer


def _publish(pp_identity):
    producer = _pp_producer()
    prompt_tokens = 10_000
    req = SimpleNamespace(
        request_id=f"pp-identity-{pp_identity}",
        num_prompt_tokens=prompt_tokens,
        num_computed_tokens=prompt_tokens,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    # 9999 transfer tokens over the stage's 512-token (256 x DCP2) blocks.
    block_ids = list(range(100, 120))
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_PP_IDENTITY", pp_identity),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=8),
    ):
        delay, params = producer.request_finished(req, block_ids)
    assert delay
    return params


def _decode_accepts(params):
    decode = _make_raiden_scheduler(is_producer=False, tp_size=8)
    parallel = decode.vllm_config.parallel_config
    parallel.decode_context_parallel_size = 8
    parallel.cp_kv_cache_interleave_size = 4
    request = SimpleNamespace(request_id="dst-req", num_prompt_tokens=10_000)
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=True),
    ):
        return decode._validate_load_params(request, params)


def test_pp_identity_producer_passes_the_unchanged_decode_check():
    params = _publish(pp_identity=True)
    assert params["src_parallelism"] == 8
    assert (params["dst_tp_size"], params["dst_dcp_size"]) == (8, 8)
    assert (params["src_dcp_size"], params["src_interleave_size"]) == (8, 4)
    assert params["dst_interleave_size"] == 4
    assert _decode_accepts(params) is None


def test_pp_producer_without_the_flag_is_refused_by_the_decode():
    params = _publish(pp_identity=False)
    assert params["src_dcp_size"] == 2
    assert "DCP identity" in _decode_accepts(params)


# ---------------------------------------------------------------------------
# Layout fingerprint across images.
# ---------------------------------------------------------------------------

# j-83aa632f logged this fingerprint on all 16 units (decode and prefill).
_J83_FINGERPRINT = "698ce2167941e64b4374300ef16f1ab528ad16cfc45c58f9bb58d829c60a8887"
_J83_VERSIONS = "torch_tpu=0.1.1+release.2026.9.22.20261003154636;libtpu=0.0.47"


def _j83_manifest(layers=3):
    named = {}
    for i in range(layers):
        named[f"model.layers.{i}.self_attn.mla_attn"] = (
            FakeTensor((16, 256, 128), 4, dtype="torch.uint32"),
            FakeTensor((16, 32, 128), 4, dtype="torch.uint32"),
        )
    named["model.layers.0.self_attn.indexer"] = FakeTensor(
        (16, 33, 4, 256), 1, dtype="torch.uint8"
    )
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=named,
        raw_tensors=(),
        block_size_tokens=256,
        indexer_seq_along_lane=True,
    )


def _layout_getter(tensor):
    if len(tensor.shape) == 3:
        return ([2, 1, 0], [[8, 128]], 0)
    return ([3, 2, 1, 0], [[4, 128], [4, 1]], 0)


def _fingerprint(versions, layers=3):
    return rlf.measured_glm_layout_fingerprint(
        _j83_manifest(layers),
        page_tokens=256,
        layout_getter=_layout_getter,
        package_version=versions,
        indexer_seq_along_lane=True,
    )


def test_pinned_versions_reproduce_the_j83_decode_fingerprint():
    pinned = rlf.pinned_fingerprint_versions(_J83_VERSIONS)
    fingerprint, payload = _fingerprint(pinned)
    assert fingerprint == _J83_FINGERPRINT
    # A layer subset fingerprints the same: the hash is per class.
    assert _fingerprint(pinned, layers=1)[0] == _J83_FINGERPRINT
    pp_image = {"torch_tpu": "0.3.0", "libtpu": "0.0.50"}
    assert _fingerprint(pp_image.__getitem__)[0] != _J83_FINGERPRINT
    assert payload["layouts"]["dsa.idx"]["page_shape"] == [33, 4, 256]


def test_version_pins_fail_closed():
    assert rlf.pinned_fingerprint_versions("") is None
    assert rlf.pinned_fingerprint_versions(" ; ") is None
    with pytest.raises(ValueError, match="not pkg=version"):
        rlf.pinned_fingerprint_versions("torch_tpu")
    with pytest.raises(ValueError, match="name no hashed package"):
        rlf.pinned_fingerprint_versions("jax=0.11")
