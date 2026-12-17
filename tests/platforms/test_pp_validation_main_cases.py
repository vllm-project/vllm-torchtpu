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
"""Main's test cases for `test_pp_validation.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.platforms import pp_validation
from vllm_torchtpu.platforms.pp_validation import validate_pipeline_parallel_config


def _config(
    pp=2,
    async_scheduling=False,
    speculative=None,
    kv_transfer=None,
    tp=1,
    layer_types=None,
    pcp=1,
    dp=1,
    ep=False,
    index_topk=None,
    nnodes=1,
    slices=None,
    kv_offloading_size=None,
):
    return SimpleNamespace(
        additional_config={} if slices is None else {"pp_slices": slices},
        cache_config=SimpleNamespace(kv_offloading_size=kv_offloading_size),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
            enable_expert_parallel=ep,
            nnodes=nnodes,
            world_size=pp * tp * pcp,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        speculative_config=speculative,
        kv_transfer_config=kv_transfer,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layer_types=layer_types, index_topk=index_topk
            )
        ),
    )


RAIDEN = SimpleNamespace(kv_connector="TPURaidenConnector", is_kv_producer=True)


RAIDEN_CONSUMER = SimpleNamespace(
    kv_connector="TPURaidenConnector", is_kv_producer=False
)


OFFLOAD = SimpleNamespace(
    kv_connector="TPURaidenOffloadingConnector", is_kv_producer=True
)


def _multi(*children):
    return SimpleNamespace(
        kv_connector="TPUMultiConnector",
        is_kv_producer=True,
        kv_connector_extra_config={
            "connectors": [{"kv_connector": name} for name in children]
        },
    )


HYBRID_24 = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(24)]


MTP_K1 = SimpleNamespace(method="mtp", num_speculative_tokens=1)


@pytest.fixture
def stage_meshes(monkeypatch):
    """A torch_tpu that builds meshes over a stage's process group."""
    monkeypatch.setattr(pp_validation, "_torch_tpu_builds_stage_meshes", lambda: True)


@pytest.fixture
def mp_backend(monkeypatch):
    monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)


def test_accepts_a_pipeline_over_slices(mp_backend):
    config = _config(pp=4, nnodes=2, slices=2)
    validate_pipeline_parallel_config(config)
    # resolved into the stages of each slice
    assert config.additional_config == {"pp_slices": [2, 2]}


@pytest.mark.parametrize(
    ("pp", "nnodes", "message"),
    [
        (3, 2, r"must divide --pipeline-parallel-size \(3\)"),
        (4, 3, r"must divide --nnodes \(3\)"),
    ],
)
def test_slices_must_split_the_stages_and_hosts_evenly(mp_backend, pp, nnodes, message):
    with pytest.raises(ValueError, match=message):
        validate_pipeline_parallel_config(_config(pp=pp, nnodes=nnodes, slices=2))


def test_slices_without_a_pipeline_are_refused(mp_backend):
    with pytest.raises(ValueError, match=r"must divide --pipeline-parallel-size \(1\)"):
        validate_pipeline_parallel_config(_config(pp=1, nnodes=2, slices=2))


@pytest.mark.parametrize("nnodes", [1, 2])
def test_a_pipeline_over_slices_rejects_data_parallelism(mp_backend, nnodes):
    # Refused before the slices are fitted to --nnodes, which a multi-host
    # data-parallel launch does not pass.
    with pytest.raises(
        NotImplementedError, match="data parallelism yet. Use --data-parallel-size 1"
    ):
        validate_pipeline_parallel_config(_config(pp=4, nnodes=nnodes, dp=2, slices=2))


@pytest.mark.parametrize("nnodes", [1, 2])
def test_a_pipeline_over_slices_rejects_the_ray_backend(monkeypatch, nnodes):
    # A Ray launch passes no --nnodes.
    monkeypatch.setenv("TPU_MULTIHOST_BACKEND", "ray")
    with pytest.raises(NotImplementedError, match="mp backend only"):
        validate_pipeline_parallel_config(_config(pp=4, nnodes=nnodes, slices=2))


@pytest.mark.parametrize(
    "kv",
    [{"kv_transfer": RAIDEN}, {"kv_offloading_size": 64.0}],
    ids=["connector", "offload"],
)
def test_a_pipeline_over_slices_rejects_a_kv_connector(mp_backend, kv):
    # --kv-offloading-size makes vLLM add its connector after this check.
    with pytest.raises(NotImplementedError, match="KV transfer connectors yet"):
        validate_pipeline_parallel_config(_config(pp=4, nnodes=2, slices=2, **kv))
    # The same setting on a pipeline in one slice stays admitted.
    validate_pipeline_parallel_config(_config(pp=4, nnodes=2, **kv))


def test_a_pipeline_over_slices_rejects_speculative_decoding(mp_backend):
    with pytest.raises(
        NotImplementedError,
        match=r"\(pp_slices\) does not support speculative decoding",
    ):
        validate_pipeline_parallel_config(
            _config(pp=4, nnodes=2, slices=2, speculative=MTP_K1)
        )
