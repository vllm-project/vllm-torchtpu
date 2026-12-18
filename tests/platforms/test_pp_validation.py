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


# Qwen3.5-0.8B: 24 layers, full attention on every fourth.
HYBRID_24 = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(24)]


def test_single_stage_accepts_everything():
    validate_pipeline_parallel_config(
        _config(pp=1, async_scheduling=True, speculative=object(), kv_transfer=object())
    )


def test_pipeline_parallel_accepts_sync_scheduling():
    validate_pipeline_parallel_config(_config(pp=2))


def test_rejects_async_scheduling_and_names_the_flag():
    with pytest.raises(
        NotImplementedError, match="async scheduling.*--no-async-scheduling"
    ):
        validate_pipeline_parallel_config(_config(pp=2, async_scheduling=True))


MTP_K1 = SimpleNamespace(method="mtp", num_speculative_tokens=1)


def test_accepts_prefill_only_mtp_k1_on_a_kv_producer():
    validate_pipeline_parallel_config(
        _config(pp=2, speculative=MTP_K1, kv_transfer=RAIDEN, layer_types=HYBRID_24)
    )


@pytest.mark.parametrize(
    "speculative, kv_transfer",
    [
        (SimpleNamespace(method="eagle3", num_speculative_tokens=1), RAIDEN),
        (SimpleNamespace(method="mtp", num_speculative_tokens=2), RAIDEN),
        # Without a consumer to hand the draft KV to, the drafts serve
        # nothing and every decode step would be refused at runtime.
        (MTP_K1, None),
        (MTP_K1, RAIDEN_CONSUMER),
    ],
)
def test_rejects_speculative_decoding_other_than_mtp_k1_on_a_producer(
    speculative, kv_transfer
):
    with pytest.raises(
        NotImplementedError, match="prefill-only MTP.*num_speculative_tokens=1"
    ):
        validate_pipeline_parallel_config(
            _config(pp=2, speculative=speculative, kv_transfer=kv_transfer)
        )


def test_rejects_kv_transfer_connectors_other_than_raiden():
    other = SimpleNamespace(kv_connector="TPUConnectorHMA")
    with pytest.raises(NotImplementedError, match="TPURaidenConnector"):
        validate_pipeline_parallel_config(_config(pp=2, kv_transfer=other))


@pytest.mark.parametrize(
    "name", ["TPURaidenConnector", "TPUConnector", "Qwen4ExpRaidenConnector"]
)
def test_accepts_the_raiden_connector(name):
    """`TPUConnector` is an alias of `TPURaidenConnector`, and
    `Qwen4ExpRaidenConnector` is its model-owned subclass; all are accepted
    identically."""
    kv_transfer = SimpleNamespace(kv_connector=name, is_kv_producer=True)
    validate_pipeline_parallel_config(_config(pp=2, kv_transfer=kv_transfer))


def test_accepts_the_raiden_offloading_connector():
    validate_pipeline_parallel_config(_config(pp=2, kv_transfer=OFFLOAD))


@pytest.mark.parametrize(
    "name", ["TPURaidenConnector", "TPUConnector", "Qwen4ExpRaidenConnector"]
)
def test_accepts_a_multi_connector_of_raiden_connectors(name):
    validate_pipeline_parallel_config(
        _config(pp=2, kv_transfer=_multi(name, "TPURaidenOffloadingConnector"))
    )


def test_rejects_a_multi_connector_with_another_child():
    with pytest.raises(NotImplementedError, match="TPUConnectorHMA"):
        validate_pipeline_parallel_config(
            _config(pp=2, kv_transfer=_multi("TPURaidenConnector", "TPUConnectorHMA"))
        )


def test_offloading_rejects_a_stage_of_linear_attention_layers_only(monkeypatch):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    with pytest.raises(
        NotImplementedError, match=r"stage 0 holds layers 0-2, linear_attention only"
    ):
        validate_pipeline_parallel_config(
            _config(pp=8, kv_transfer=OFFLOAD, layer_types=HYBRID_24)
        )


@pytest.mark.parametrize(
    "name", ["TPURaidenConnector", "TPUConnector", "Qwen4ExpRaidenConnector"]
)
def test_raiden_rejects_a_stage_of_linear_attention_layers_only(monkeypatch, name):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    kv_transfer = SimpleNamespace(kv_connector=name, is_kv_producer=True)
    with pytest.raises(
        NotImplementedError,
        match=r"stage 0 holds layers 0-2, linear_attention "
        r"only.*VLLM_PP_LAYER_PARTITION",
    ):
        validate_pipeline_parallel_config(
            _config(pp=8, kv_transfer=kv_transfer, layer_types=HYBRID_24)
        )


def test_raiden_accepts_stages_that_each_hold_full_attention(monkeypatch):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    validate_pipeline_parallel_config(
        _config(pp=4, kv_transfer=RAIDEN, layer_types=HYBRID_24)
    )


def test_raiden_partition_check_honors_the_layer_partition(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,4,4,4,4,4")
    validate_pipeline_parallel_config(
        _config(pp=6, kv_transfer=RAIDEN, layer_types=HYBRID_24)
    )


def test_linear_attention_stages_are_fine_without_kv_transfer():
    validate_pipeline_parallel_config(_config(pp=8, layer_types=HYBRID_24))


def test_rejects_tensor_parallel_stages():
    with pytest.raises(NotImplementedError, match="tensor-parallel-size 1"):
        validate_pipeline_parallel_config(_config(pp=2, tp=4))


@pytest.fixture
def stage_meshes(monkeypatch):
    """A torch_tpu that builds meshes over a stage's process group."""
    monkeypatch.setattr(pp_validation, "_torch_tpu_builds_stage_meshes", lambda: True)


def test_accepts_context_parallel_stages(stage_meshes):
    validate_pipeline_parallel_config(_config(pp=4, pcp=2))


def test_rejects_context_parallel_stages_on_world_size_meshes(monkeypatch):
    monkeypatch.setattr(pp_validation, "_torch_tpu_builds_stage_meshes", lambda: False)
    with pytest.raises(NotImplementedError, match="stages of several devices"):
        validate_pipeline_parallel_config(_config(pp=4, pcp=2, kv_transfer=RAIDEN))


def test_rejects_expert_parallel_stages_on_world_size_meshes(monkeypatch):
    monkeypatch.setattr(pp_validation, "_torch_tpu_builds_stage_meshes", lambda: False)
    with pytest.raises(NotImplementedError, match="stages of several devices"):
        validate_pipeline_parallel_config(_config(pp=4, dp=2, ep=True))


def test_pipeline_stages_of_one_device_skip_the_torch_tpu_check(monkeypatch):
    def unexpected():
        raise AssertionError("probed torch_tpu for a stage of one device")

    monkeypatch.setattr(pp_validation, "_torch_tpu_builds_stage_meshes", unexpected)
    validate_pipeline_parallel_config(_config(pp=8))
    validate_pipeline_parallel_config(_config(pp=4, dp=2))
    validate_pipeline_parallel_config(_config(pp=8, ep=True))


def test_rejects_other_kv_transfer_with_context_parallel_stages(stage_meshes):
    other = SimpleNamespace(kv_connector="TPUConnectorHMA")
    with pytest.raises(NotImplementedError, match="context-parallel stages"):
        validate_pipeline_parallel_config(_config(pp=4, pcp=2, kv_transfer=other))


def test_raiden_accepts_context_parallel_stages(stage_meshes):
    validate_pipeline_parallel_config(_config(pp=4, pcp=2, kv_transfer=RAIDEN))


def test_offloading_accepts_context_parallel_stages(stage_meshes):
    validate_pipeline_parallel_config(_config(pp=4, pcp=2, kv_transfer=OFFLOAD))


def test_accepts_the_ray_v2_executor(monkeypatch):
    monkeypatch.setenv("TPU_MULTIHOST_BACKEND", "ray")
    validate_pipeline_parallel_config(_config(pp=2))


def test_raiden_accepts_stages_of_sparse_attention_layers(monkeypatch):
    # GLM-5.2: every layer is sparse attention with its own latent cache.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    validate_pipeline_parallel_config(
        _config(pp=8, kv_transfer=RAIDEN, layer_types=["deepseek_sparse_attention"] * 8)
    )


def test_the_handoff_accepts_pcp_stages_and_raiden(monkeypatch, stage_meshes):
    monkeypatch.setenv("TPU_PP_HANDOFF", "buffered")
    monkeypatch.delenv("TPU_PP_HANDOFF_DEPTH", raising=False)
    validate_pipeline_parallel_config(_config(pp=4, pcp=8, kv_transfer=RAIDEN))
    validate_pipeline_parallel_config(_config(pp=8, kv_transfer=OFFLOAD))


def test_the_handoff_needs_a_depth_of_at_least_one(monkeypatch):
    monkeypatch.setenv("TPU_PP_HANDOFF", "buffered")
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "0")
    with pytest.raises(ValueError, match="TPU_PP_HANDOFF_DEPTH must be at least 1"):
        validate_pipeline_parallel_config(_config(pp=2))


def test_the_handoff_depth_stays_within_the_receive_flags(monkeypatch):
    monkeypatch.setenv("TPU_PP_HANDOFF", "buffered")
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "6")
    validate_pipeline_parallel_config(_config(pp=8))
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "7")
    with pytest.raises(ValueError, match="at most 8 receives can be outstanding"):
        validate_pipeline_parallel_config(_config(pp=8))
    # four stages keep six steps in flight; the last of two holds one
    validate_pipeline_parallel_config(_config(pp=4))
    validate_pipeline_parallel_config(_config(pp=2))


def test_a_model_with_a_top_k_table_hands_on_two_tensors_per_forward(monkeypatch):
    monkeypatch.setenv("TPU_PP_HANDOFF", "buffered")
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "3")
    validate_pipeline_parallel_config(_config(pp=4))
    with pytest.raises(ValueError, match="2 per forward"):
        validate_pipeline_parallel_config(_config(pp=4, index_topk=2048))
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "2")
    validate_pipeline_parallel_config(_config(pp=4, index_topk=2048))


@pytest.mark.parametrize(
    "name,remedy",
    [
        ("TPU_PP_LAZY_PUSH", "Unset it"),
        (
            "TPU_PP_DYNAMIC_CHUNKS",
            "set TPU_PP_LONE_PROMPT_CHUNKS and TPU_PP_EQUAL_COST_CHUNKS instead",
        ),
    ],
)
def test_a_removed_pipeline_env_var_that_is_still_set_fails(monkeypatch, name, remedy):
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=f"{name} has been removed; .*{remedy}"):
        validate_pipeline_parallel_config(_config(pp=2))
    # Without a pipeline it changes nothing.
    validate_pipeline_parallel_config(_config(pp=1))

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


@pytest.mark.parametrize("handoff", ["wave", "ring"])
def test_a_pipeline_over_slices_rejects_non_buffered_handoff(
    monkeypatch, mp_backend, handoff
):
    monkeypatch.setenv("TPU_PP_HANDOFF", handoff)
    with pytest.raises(
        NotImplementedError,
        match=rf"TPU_PP_HANDOFF='{handoff}'; only 'buffered'",
    ):
        validate_pipeline_parallel_config(_config(pp=2, nnodes=2, slices=[1, 1]))
    # The same handoff on a single-slice pipeline stays admitted.
    validate_pipeline_parallel_config(_config(pp=2, nnodes=2))


@pytest.fixture
def ring(monkeypatch):
    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    monkeypatch.delenv("TPU_PP_RING_DEPTH", raising=False)


def test_the_ring_keeps_the_rejections(ring):
    with pytest.raises(NotImplementedError, match="tensor-parallel-size 1"):
        validate_pipeline_parallel_config(_config(pp=2, tp=4))
    with pytest.raises(NotImplementedError, match="async scheduling"):
        validate_pipeline_parallel_config(_config(pp=2, async_scheduling=True))


def test_the_ring_accepts_context_parallel_stages_and_raiden(ring, stage_meshes):
    validate_pipeline_parallel_config(_config(pp=4, pcp=8, kv_transfer=RAIDEN))
    validate_pipeline_parallel_config(_config(pp=8, kv_transfer=OFFLOAD))


def test_the_ring_needs_a_depth_of_at_least_one(monkeypatch, ring):
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "0")
    with pytest.raises(ValueError, match="TPU_PP_RING_DEPTH must be at least 1"):
        validate_pipeline_parallel_config(_config(pp=2))
    # the wave has no depth to check
    monkeypatch.setenv("TPU_PP_HANDOFF", "wave")
    validate_pipeline_parallel_config(_config(pp=2))


def test_the_ring_depth_stays_within_the_receive_flags(monkeypatch, ring):
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "6")
    validate_pipeline_parallel_config(_config(pp=8))
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "7")
    with pytest.raises(ValueError, match="at most 8 receives can be outstanding"):
        validate_pipeline_parallel_config(_config(pp=8))
    # four stages keep four steps in flight; the last of two holds one
    validate_pipeline_parallel_config(_config(pp=4))
    validate_pipeline_parallel_config(_config(pp=2))
    # the wave posts no receives
    monkeypatch.setenv("TPU_PP_HANDOFF", "wave")
    validate_pipeline_parallel_config(_config(pp=8))


def test_a_model_with_a_top_k_table_hands_on_two_tensors_per_forward_ring(
    monkeypatch, ring
):
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "3")
    validate_pipeline_parallel_config(_config(pp=4))
    with pytest.raises(ValueError, match="2 per forward"):
        validate_pipeline_parallel_config(_config(pp=4, index_topk=2048))
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "2")
    validate_pipeline_parallel_config(_config(pp=4, index_topk=2048))
