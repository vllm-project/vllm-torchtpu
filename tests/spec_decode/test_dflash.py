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

import inspect
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch._dynamo
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import _patch_dflash_drafting_slot_budget
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.platforms.tpu_platform import _get_token_paddings
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode import utils as spec_decode_utils
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import DraftChunkInputs


def _make_proposer(
    draft_tp: int | None = 1,
    target_tp: int = 1,
    target_layer_ids: list[int] | None = None,
) -> DFlashProposer:
    hf_config_mock = mock.MagicMock()
    hf_config_mock.to_dict.return_value = {
        "dflash_config": {
            "mask_token_id": 0,
            "target_layer_ids": [1, 2]
            if target_layer_ids is None
            else target_layer_ids,
        }
    }

    speculative_config = SimpleNamespace(
        num_speculative_tokens=4,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(hf_config=hf_config_mock),
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn": mock.MagicMock(),
                "model.layers.1.self_attn": mock.MagicMock(),
            },
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=target_tp,
            is_moe_model=False,
            use_sequence_parallel_moe=False,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return DFlashProposer(runner=runner, vllm_config=vllm_config)


def _make_vocab_models():
    target_embed = torch.nn.Embedding(3, 2)
    target_embed.org_vocab_size = 3
    draft_embed = torch.nn.Embedding(3, 2)
    draft_embed.org_vocab_size = 3
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        set_aux_hidden_state_layers=lambda _: None,
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed, layers=[]),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        get_draft_attn_causal=lambda: [],
        logits_processor=SimpleNamespace(_gather_logits=lambda logits: logits.clone()),
        has_own_embed_tokens=False,
        has_own_lm_head=False,
    )
    return draft, target


def _fake_gather_sharded_weight(module):
    weight = module.weight.detach().clone()
    return weight, weight.shape[0], weight.shape[1], weight.device


@pytest.mark.parametrize("draft_tp,target_tp", [(1, 1), (1, 8), (8, 8)])
def test_load_model_vocab_weights_follow_tp_layout(draft_tp, target_tp, monkeypatch):
    proposer = _make_proposer(draft_tp=draft_tp, target_tp=target_tp)
    draft, target = _make_vocab_models()

    def load_draft_model():
        proposer.draft_model = draft

    proposer._load_draft_model = load_draft_model
    monkeypatch.setattr(
        spec_decode_utils, "gather_sharded_weight", _fake_gather_sharded_weight
    )

    with mock.patch(
        "vllm_torchtpu.spec_decode.dflash.get_layers_from_vllm_config", return_value={}
    ):
        proposer.load_model(target)

    if draft_tp == target_tp:
        assert draft.model.embed_tokens is target.model.embed_tokens
        assert draft.lm_head is target.lm_head
    else:
        assert draft.model.embed_tokens is not target.model.embed_tokens
        assert torch.equal(
            draft.model.embed_tokens.weight, target.model.embed_tokens.weight
        )
        assert draft.lm_head is not target.lm_head
        assert torch.equal(draft.lm_head.weight, target.lm_head.weight)


def test_propose_empty_batch():
    proposer = _make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(input_batch=SimpleNamespace(num_reqs=0))
    assert proposer.propose([], [], None, None) == []


def _make_precompile_proposer(
    num_tokens_paddings: list[int], num_reqs_max_model_len: int
) -> DFlashProposer:
    """A K=7 (block_size 8) proposer whose precompile records the shapes."""
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.speculative_config.num_speculative_tokens = 7
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            context_proj=SimpleNamespace(weight=torch.empty((1, 32))),
            embed_tokens=SimpleNamespace(weight=torch.empty((1, 1))),
        )
    )
    proposer.runner = SimpleNamespace(
        num_reqs_max_model_len=num_reqs_max_model_len,
        num_reqs_most_model_len=None,
        most_model_len=None,
        max_num_blocks_per_req=4,
        num_tokens_paddings=num_tokens_paddings,
        _is_dspark_pd_producer=False,
        _precompile_timed=mock.MagicMock(
            return_value=mock.MagicMock(
                __enter__=mock.MagicMock(return_value=None),
                __exit__=mock.MagicMock(return_value=False),
            )
        ),
    )
    proposer._dummy_precompute_and_update_kv_cache = mock.MagicMock()
    proposer._dummy_draft_forward = mock.MagicMock()
    return proposer


def _precompiled_sizes(proposer: DFlashProposer) -> tuple[list[int], list[int]]:
    """(KV-update sizes, draft-forward sizes) precompile warmed."""
    return (
        [
            call.kwargs["num_tokens"]
            for call in proposer._dummy_precompute_and_update_kv_cache.call_args_list
        ],
        [
            call.kwargs["num_tokens"]
            for call in proposer._dummy_draft_forward.call_args_list
        ],
    )


def test_precompile_skips_sub_block_draft_forward():
    proposer = _make_precompile_proposer([1, 8, 16, 512], num_reqs_max_model_len=8)

    proposer.precompile()

    kv_sizes, draft_sizes = _precompiled_sizes(proposer)
    assert kv_sizes == [1, 8, 16, 512]
    # 1 is skipped (sub-block); 512 stays: _get_padded_len rounds the
    # 8-req * 8-token upper bound (64) up to the next runner bucket.
    assert draft_sizes == [8, 16, 512]


@pytest.mark.parametrize(
    ("num_tokens_paddings", "num_reqs_max_model_len", "draft_paddings"),
    [
        # A full chunk fits the target's buckets: nothing is added.
        ([16, 32, 64], 4, [16, 32, 64]),
        # 16 reqs * 8 tokens outgrows the largest target bucket.
        ([16, 32, 64], 16, [16, 32, 64, 128]),
        # Doubling stops at the bound, as the target's buckets stop at the
        # token budget.
        ([16, 32, 40], 7, [16, 32, 40, 56]),
        ([16, 32], 32, [16, 32, 64, 128, 256]),
    ],
)
def test_draft_buckets_cover_a_full_chunk(
    num_tokens_paddings, num_reqs_max_model_len, draft_paddings
):
    proposer = _make_precompile_proposer(num_tokens_paddings, num_reqs_max_model_len)

    assert proposer._draft_token_paddings() == draft_paddings
    with pytest.raises(RuntimeError, match="exceeds the largest draft bucket"):
        proposer._get_padded_len(draft_paddings[-1] + 1)


def test_precompile_warms_draft_only_buckets():
    proposer = _make_precompile_proposer([16, 32, 64], num_reqs_max_model_len=16)

    proposer.precompile()

    kv_sizes, draft_sizes = _precompiled_sizes(proposer)
    # The KV-update pass runs at the target's bucket; only the draft forward
    # runs at the draft-only bucket past it.
    assert kv_sizes == [16, 32, 64]
    assert draft_sizes == [16, 32, 64, 128]


# Matches _make_precompile_proposer (K=7, block_size 8).
NUM_SPEC_TOKENS = 7


def _spec_config(method: str, parallel_drafting: bool = True) -> SpeculativeConfig:
    """A real SpeculativeConfig for ``method`` without loading a drafter."""
    spec = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=NUM_SPEC_TOKENS,
        prompt_lookup_max=3,
        prompt_lookup_min=1,
    )
    spec.method = method
    spec.parallel_drafting = parallel_drafting
    return spec


@pytest.fixture
def install_slot_patch(monkeypatch):
    # Platform activation in earlier tests may have installed the patch
    # already, so unwrap to upstream's getter. Teardown restores the property
    # the test found.
    prop = SpeculativeConfig.__dict__["max_num_new_slots_for_drafting"]
    monkeypatch.setattr(
        SpeculativeConfig,
        "max_num_new_slots_for_drafting",
        property(inspect.unwrap(prop.fget)),
    )
    return _patch_dflash_drafting_slot_budget


def _build_scheduler(max_num_batched_tokens: int, method: str) -> Scheduler:
    kv_block_size = 16
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
        ),
        cache_config=CacheConfig(
            block_size=kv_block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )
    num_blocks = 32
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=kv_block_size,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=kv_block_size,
    )
    # Scheduler.schedule() reads the drafting slots from the config every step.
    scheduler.vllm_config.speculative_config = _spec_config(method)
    return scheduler


def _add_request(scheduler: Scheduler, request_id: str, num_prompt_tokens: int):
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    scheduler.add_request(
        Request(request_id, list(range(num_prompt_tokens)), params, None)
    )


@pytest.mark.parametrize(
    ("method", "parallel_drafting", "upstream_slots", "tpu_slots"),
    [
        ("dflash", True, NUM_SPEC_TOKENS, 0),
        ("dspark", True, NUM_SPEC_TOKENS - 1, 0),
        # Methods without a TPU block drafter keep upstream's charge.
        ("eagle3", True, NUM_SPEC_TOKENS - 1, NUM_SPEC_TOKENS - 1),
        ("draft_model", True, NUM_SPEC_TOKENS, NUM_SPEC_TOKENS),
        ("draft_model", False, 1, 1),
        ("ngram", False, 0, 0),
    ],
)
def test_only_tpu_block_drafters_stop_charging_slots(
    install_slot_patch, method, parallel_drafting, upstream_slots, tpu_slots
):
    spec = _spec_config(method, parallel_drafting)
    assert spec.max_num_new_slots_for_drafting == upstream_slots
    install_slot_patch()
    assert spec.max_num_new_slots_for_drafting == tpu_slots


def test_slot_patch_installs_once(install_slot_patch):
    install_slot_patch()
    installed = SpeculativeConfig.__dict__["max_num_new_slots_for_drafting"]
    install_slot_patch()
    assert SpeculativeConfig.__dict__["max_num_new_slots_for_drafting"] is installed


@pytest.mark.parametrize(
    ("method", "expected_prefill"),
    [
        # TPU block drafter: its K - 1 drafting slots go to prefill.
        ("dspark", 40),
        # PARD has no TPU block drafter and keeps its K-slot charge.
        ("draft_model", 40 - NUM_SPEC_TOKENS),
    ],
)
def test_tpu_block_drafter_slots_go_to_prefill(
    install_slot_patch, method, expected_prefill
):
    install_slot_patch()
    scheduler = _build_scheduler(max_num_batched_tokens=40, method=method)
    _add_request(scheduler, "prefill", 96)

    assert scheduler.schedule().num_scheduled_tokens == {"prefill": expected_prefill}


def test_uncharged_draft_stays_in_precompiled_buckets(install_slot_patch):
    """Without the charge a step's draft outgrows the token budget.

    Each scheduled request drafts a full block however few tokens it was
    scheduled, so short requests plus one cut off by the budget draft more
    tokens than max_num_batched_tokens. DFlash must still pad that draft to a
    bucket precompile warmed.
    """
    install_slot_patch()
    budget = 40
    scheduler = _build_scheduler(max_num_batched_tokens=budget, method="dflash")
    for i in range(6):
        _add_request(scheduler, f"short{i}", 5)
    _add_request(scheduler, "long", 96)

    scheduled = scheduler.schedule().num_scheduled_tokens
    # The budget ends partway through "long".
    assert scheduled["long"] == budget - 6 * 5
    proposer = _make_precompile_proposer(
        _get_token_paddings(16, budget),
        num_reqs_max_model_len=scheduler.vllm_config.scheduler_config.max_num_seqs,
    )
    draft_tokens = len(scheduled) * proposer.block_size
    assert draft_tokens > max(proposer.runner.num_tokens_paddings)

    proposer.precompile()

    _, draft_sizes = _precompiled_sizes(proposer)
    assert proposer._get_padded_len(draft_tokens) in draft_sizes


@pytest.mark.tpu_test
@pytest.mark.parametrize("has_upstream_hook", [False, True])
def test_tpu_precompute_context_kv(device, has_upstream_hook):
    # Setup dimension sizes
    L = 2  # layers
    nkv = 2  # KV heads
    hd = 8  # head dim
    target_hidden_size = 32
    num_ctx = 3  # token count

    proposer = _make_proposer(draft_tp=1)

    # Create random hidden states and positions
    hidden_states = torch.randn(
        (num_ctx, target_hidden_size), dtype=torch.float32, device=device
    )
    positions = torch.tensor([10, 11, 12], dtype=torch.int32, device=device)

    # Create draft model mock
    self_model = mock.MagicMock()

    # Initialize fused weight matrix
    fused_weight = torch.randn(
        (L * 2 * nkv * hd, target_hidden_size), dtype=torch.float32, device=device
    )
    self_model._fused_kv_weight = fused_weight
    del self_model.fc
    del self_model.hidden_norm
    self_model._fused_kv_bias = None

    # Split the fused weight to mock individual layers eagerly
    # all_kv shape: [num_ctx, L, 2, nkv, hd]
    # Weight shape: [L, 2, nkv, hd, target_hidden_size]
    weight_structured = fused_weight.view(L, 2, nkv, hd, target_hidden_size)

    # Define layers and their proj weights
    layers = []
    for i in range(L):
        layer = mock.MagicMock()
        layer.self_attn.head_dim = hd
        layer.self_attn.num_kv_heads = nkv
        layer.self_attn.num_heads = nkv
        del layer.self_attn.k_norm

        # Extract individual weights for assertion comparison
        k_w = weight_structured[i, 0].reshape(nkv * hd, target_hidden_size)
        v_w = weight_structured[i, 1].reshape(nkv * hd, target_hidden_size)

        layer.self_attn.k_proj = torch.nn.Linear(
            target_hidden_size, nkv * hd, bias=False
        ).to(device)
        layer.self_attn.k_proj.weight.data.copy_(k_w)

        layer.self_attn.v_proj = torch.nn.Linear(
            target_hidden_size, nkv * hd, bias=False
        ).to(device)
        layer.self_attn.v_proj.weight.data.copy_(v_w)

        layers.append(layer)

    self_model.layers = layers

    # Mock rotary_emb: adds positions to keys to verify they map 1-to-1
    def mock_rotary_emb(positions_rep, dummy_q, keys_flat):
        # positions_rep has shape [L * num_ctx]
        # keys_flat has shape [L * num_ctx, nkv, hd]
        roped_k = keys_flat + positions_rep.view(-1, 1, 1).to(keys_flat.dtype)
        return dummy_q, roped_k

    self_model.layers[0].self_attn.rotary_emb = mock_rotary_emb

    proposer.draft_model = SimpleNamespace(model=self_model)
    upstream_hook = mock.Mock(
        side_effect=AssertionError("The upstream context-KV hook must not run on TPU")
    )
    if has_upstream_hook:
        proposer.draft_model.precompute_and_store_context_kv = upstream_hook

    # Initialize mock forward implementations on the layers to record outputs
    for layer in layers:
        layer.self_attn.attn.impl = mock.MagicMock()
        layer.self_attn.attn.impl.forward = mock.MagicMock(
            side_effect=lambda **kwargs: kwargs["key"]
        )

    # 1. Run compiled/batched math eagerly inside test suite
    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    dummy_md = mock.MagicMock()
    fn_eager(proposer, hidden_states, positions, tuple([dummy_md] * L))
    upstream_hook.assert_not_called()

    # Extract roped keys and values from the mocked layer forward calls
    roped_k_list = []
    all_v_list = []
    for layer in layers:
        call_kwargs = layer.self_attn.attn.impl.forward.call_args[1]
        roped_k_list.append(call_kwargs["key"])
        all_v_list.append(call_kwargs["value"])
    roped_k_all = torch.stack(roped_k_list, dim=0)
    all_v = torch.stack(all_v_list, dim=0)

    # 2. Compute expected values layer-by-layer eagerly
    expected_ks = []
    expected_vs = []

    for i in range(L):
        layer = self_model.layers[i]
        # Project target hidden to layer keys and values
        k_proj_out = layer.self_attn.k_proj(hidden_states).view(num_ctx, nkv, hd)
        v_proj_out = layer.self_attn.v_proj(hidden_states).view(num_ctx, nkv, hd)

        # Apply RoPE layer-by-layer
        dummy_q_i = torch.zeros_like(k_proj_out)
        _, k_roped_i = mock_rotary_emb(positions, dummy_q_i, k_proj_out)

        expected_ks.append(k_roped_i)
        expected_vs.append(v_proj_out)

    expected_k_all = torch.stack(expected_ks, dim=0)
    expected_v_all = torch.stack(expected_vs, dim=0)

    # 3. Assert exact equality
    assert torch.allclose(roped_k_all, expected_k_all, atol=1e-5)
    assert torch.allclose(all_v, expected_v_all, atol=1e-5)


@pytest.mark.tpu_test
def test_tpu_precompute_context_kv_uses_explicit_tpu_hook(device):
    proposer = _make_proposer(draft_tp=1)
    hidden_states = torch.randn(3, 32, device=device)
    positions = torch.arange(3, device=device)
    metadata = (SimpleNamespace(),)
    expected = torch.randn(3, 16, device=device)
    tpu_hook = mock.Mock(return_value=expected)
    upstream_hook = mock.Mock(
        side_effect=AssertionError("The upstream context-KV hook must not run on TPU")
    )
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(),
        tpu_precompute_and_store_context_kv=tpu_hook,
        precompute_and_store_context_kv=upstream_hook,
    )

    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    result = fn_eager(proposer, hidden_states, positions, metadata)

    assert result is expected
    tpu_hook.assert_called_once_with(hidden_states, positions, metadata)
    upstream_hook.assert_not_called()


def _make_chunk(
    num_reqs,
    start_index,
    device,
    query_start_loc_np,
    position_ids,
    aux_hidden_states=None,
    seq_lens=None,
):
    query_start_loc = (
        torch.from_numpy(query_start_loc_np).to(device)
        if query_start_loc_np is not None
        else None
    )

    if aux_hidden_states is None:
        num_tokens = max(1, int(position_ids.shape[-1]))
        aux_hidden_states = [
            torch.zeros((num_tokens, 32), dtype=torch.float32, device=device)
        ]

    return DraftChunkInputs(
        input_ids=None,
        position_ids=position_ids,
        query_start_loc_np=query_start_loc_np,
        attn_ctx=SimpleNamespace(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            use_max_model_len=True,
            position_ids_override=None,
            # [decode_end, prefill_end, num_reqs]: the compiled input builders
            # read the live request count from its last entry on device.
            request_distribution=torch.tensor(
                [0, 0, num_reqs], dtype=torch.int32, device=device
            ),
        ),
        start_index=start_index,
        num_reqs=num_reqs,
        aux_hidden_states=aux_hidden_states,
        attn_metadata={
            "dummy_layer": SimpleNamespace(
                block_tables=torch.ones(10, dtype=torch.int32, device=device),
                seq_lens=seq_lens,
            )
        },
    )


@pytest.mark.tpu_test
def test_prepare_dflash_inputs(device):
    proposer = _make_proposer(draft_tp=1)
    K = 3
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        device=device,
        num_tokens_paddings=[8, 16, 32],
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        num_reqs=2,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        position_ids=torch.tensor(
            [10, 11, 12, 40, 41, 0, 0, 0], dtype=torch.int32, device=device
        ),
    )

    next_tokens_device = torch.tensor(
        [[101, 102, 103, -1], [201, 202, -1, -1]], dtype=torch.int32, device=device
    )

    input_ids, position_ids, seq_lens = proposer._prepare_dflash_inputs(
        chunk, next_tokens_device=next_tokens_device
    )

    assert input_ids.shape == (8,)
    assert position_ids.shape == (8,)
    assert torch.equal(
        input_ids,
        torch.tensor([103, 0, 0, 0, 202, 0, 0, 0], dtype=torch.int32, device=device),
    )
    assert torch.equal(
        position_ids,
        torch.tensor(
            [13, 14, 15, 16, 42, 43, 44, 45], dtype=torch.int32, device=device
        ),
    )


def test_missing_target_layer_ids():
    with pytest.raises(ValueError, match="target layer ids"):
        _make_proposer(target_layer_ids=[])


def test_update_draft_kv_cache_from_target_unit():
    device = torch.device("cpu")
    proposer = _make_proposer(draft_tp=1)
    proposer._tpu_precompute_and_update_kv_cache = mock.MagicMock(
        return_value=(None, [])
    )

    slot_mapping = torch.zeros(8, dtype=torch.int32, device=device)
    proposer._compute_slot_mapping = mock.MagicMock(return_value=slot_mapping)
    proposer._draft_attn_layer_names = {"dummy_layer"}
    proposer.runner = SimpleNamespace(
        device=device,
        kv_caches=[torch.zeros((1, 8, 2, 2, 16), dtype=torch.float32, device=device)],
        block_size=8,
        num_tokens_paddings=[8, 16, 32],
        mesh=None,
        _dp_lockstep_enabled=lambda: False,
        _draft_hbm_slot_lut=None,
    )

    draft_model = mock.MagicMock()
    layer_mock1 = mock.MagicMock()
    layer_mock1.self_attn.attn.impl = mock.MagicMock()
    layer_mock2 = mock.MagicMock()
    layer_mock2.self_attn.attn.impl = mock.MagicMock()
    # Draft layers resolve their metadata by name; an unnamed layer is an
    # error, not a cue to borrow another group's block table.
    layer_mock1.self_attn.attn.layer_name = "dummy_layer"
    layer_mock2.self_attn.attn.layer_name = "dummy_layer"
    draft_model.model.layers = [layer_mock1, layer_mock2]
    proposer.draft_model = draft_model
    proposer.num_target_layers = 2

    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3]),
        position_ids=torch.zeros(3),
        aux_hidden_states=[torch.zeros((3, 32), dtype=torch.float32, device=device)],
    )

    proposer._update_draft_kv_cache_from_target(chunk)

    proposer._tpu_precompute_and_update_kv_cache.assert_called_once()

    # Empty aux_hidden_states is an invalid DFlash runtime state: fail fast
    # with RuntimeError (rather than IndexError or silently skipping the write
    # / dropping an EP-DP collective).
    proposer._tpu_precompute_and_update_kv_cache.reset_mock()
    empty = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3]),
        position_ids=torch.zeros(3),
        aux_hidden_states=[],
    )
    with pytest.raises(RuntimeError, match="aux_hidden_states"):
        proposer._update_draft_kv_cache_from_target(empty)
    proposer._tpu_precompute_and_update_kv_cache.assert_not_called()

    # Multi-chunk steps validate every chunk before chunk 0 executes a KV update.
    with pytest.raises(RuntimeError, match="aux_hidden_states"):
        proposer._update_context_kv([chunk, empty])
    proposer._tpu_precompute_and_update_kv_cache.assert_not_called()


@pytest.mark.parametrize("takes_rows", [False, True])
def test_load_model_shards_aux_for_a_draft_that_takes_rows(takes_rows):
    proposer = _make_proposer(draft_tp=1)
    draft, target = _make_vocab_models()
    if takes_rows:
        attrs = {"takes_row_sharded_aux": True}
        draft = type("RowDraft", (SimpleNamespace,), attrs)(**vars(draft))
    sharded = []
    target.shard_aux_hidden_states = lambda: sharded.append(True)
    target.aux_hidden_state_rows = lambda n: n // 8

    def load_draft_model():
        proposer.draft_model = draft

    proposer._load_draft_model = load_draft_model
    with mock.patch(
        "vllm_torchtpu.spec_decode.dflash.get_layers_from_vllm_config", return_value={}
    ):
        proposer.load_model(target)

    assert sharded == ([True] if takes_rows else [])
    assert proposer._aux_rows(64) == (8 if takes_rows else 64)


def test_update_draft_kv_cache_takes_row_sharded_aux():
    """Aux states the target hands over row-sharded (its
    `aux_hidden_state_rows`) reach the context-KV update with every position
    of the step, and the dummy update compiles at those rows."""
    device = torch.device("cpu")
    proposer = _make_proposer(draft_tp=1)
    proposer._tpu_precompute_and_update_kv_cache = mock.MagicMock()
    proposer._build_draft_layer_metadata = mock.MagicMock(return_value=())
    proposer.runner = SimpleNamespace(mesh=None, device=device)
    proposer._target_aux_rows = lambda n: n // 4 if n >= 8 else n
    sharded = [torch.zeros((2, 32), dtype=torch.bfloat16) for _ in range(2)]
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 8]),
        position_ids=torch.arange(8),
        aux_hidden_states=sharded,
    )

    proposer._update_draft_kv_cache_from_target(chunk)

    hidden, positions, _ = proposer._tpu_precompute_and_update_kv_cache.call_args.args
    assert hidden is sharded
    torch.testing.assert_close(positions, torch.arange(8))
    assert proposer._aux_rows(8) == 2 and proposer._aux_rows(4) == 4


@pytest.mark.tpu_test
def test_propose_unit(device):
    proposer = _make_proposer(draft_tp=1)
    K = 3
    proposer.speculative_config.num_speculative_tokens = K
    proposer._draft_attn_layer_names = {"dummy_layer"}
    proposer.runner = SimpleNamespace(
        device=device,
        input_batch=SimpleNamespace(num_reqs=2),
        _attn_metadata_builder_ctx=None,
        max_num_blocks_per_req=2,
        _attn_layer_names={"dummy_layer"},
        build_attention_metadata_for_layers=mock.MagicMock(return_value={}),
        mesh=None,
        _is_async_drafter=True,
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
        _dp_step_num_chunks=0,
    )

    chunk = _make_chunk(
        num_reqs=2,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 2, 4]),
        position_ids=torch.zeros(4),
    )
    proposer.draft_chunks = [chunk]

    proposer._prepare_dflash_inputs = mock.MagicMock(
        return_value=(
            torch.zeros(8, dtype=torch.int32, device=device),
            torch.zeros(8, dtype=torch.int32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
        )
    )
    proposer._update_draft_kv_cache_from_target = mock.MagicMock()

    logits = torch.zeros((8, 1000), dtype=torch.float32, device=device)
    logits[1, 500] = 100.0
    logits[2, 501] = 100.0
    logits[3, 502] = 100.0
    logits[5, 600] = 100.0
    logits[6, 601] = 100.0
    logits[7, 602] = 100.0

    expected_tokens = torch.tensor([[500, 501, 502], [600, 601, 602]], device=device)
    proposer._dflash_forward_and_sample = mock.MagicMock(
        return_value=(expected_tokens, torch.zeros(8, 32, device=device))
    )

    draft_tokens = proposer.propose(
        sampled_token_ids=[[10], [20]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=np.array([0, 0]),
        scheduler_output=None,
        next_tokens_per_chunk=[torch.zeros((2, 4), dtype=torch.int32, device=device)],
    )

    assert draft_tokens == [[500, 501, 502], [600, 601, 602]]
    proposer._prepare_dflash_inputs.assert_called_once()
    proposer._update_draft_kv_cache_from_target.assert_called_once()
    proposer._dflash_forward_and_sample.assert_called_once()


def _padding_mask_at_draft_forward(proposer, run, num_rows: int) -> list[bool]:
    """Run `run()` with the padding mask left in a target step's state and
    return the mask the draft forward saw."""
    state = TokenPaddingState.create(32, torch.device("cpu"))
    # A target step with 3 real rows of 16: stale for any draft forward.
    state.update(3, 16)
    seen = []

    def _forward(input_ids, positions, block_size):
        seen.append(state.get_local_padding_mask(num_rows).tolist())
        num_reqs = input_ids.shape[0] // block_size
        return torch.zeros((num_reqs, block_size - 1), dtype=torch.int64), None

    proposer._dflash_forward_and_sample = _forward
    token_padding.set_padding_state(state)
    try:
        run()
    finally:
        token_padding.set_padding_state(None)
    assert len(seen) == 1
    return seen[0]


def test_propose_marks_padding_for_draft_rows():
    proposer = _make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        input_batch=SimpleNamespace(num_reqs=2),
        mesh=None,
        max_num_reqs=8,
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
    )
    proposer.draft_chunks = [
        SimpleNamespace(
            num_reqs=2,
            start_index=0,
            aux_hidden_states=[torch.zeros((2, 32))],
            # The live count reaches the builders as a device scalar.
            attn_ctx=SimpleNamespace(
                request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32)
            ),
        )
    ]
    proposer._update_draft_kv_cache_from_target = mock.MagicMock()
    # 2 requests x block 4 = 8 real draft rows, padded to a 16-row bucket.
    proposer._prepare_dflash_inputs = mock.MagicMock(
        return_value=(
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )
    )
    proposer._build_draft_attn_metadata = mock.MagicMock(return_value={})

    mask = _padding_mask_at_draft_forward(
        proposer,
        lambda: proposer.propose(
            [], [], None, None, return_device=True, device_seed=[torch.zeros(2)]
        ),
        num_rows=16,
    )

    assert mask == [False] * 8 + [True] * 8


def test_dummy_draft_forward_marks_all_rows_padding(monkeypatch):
    proposer = _make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        mesh=None,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
    )
    proposer._build_attn_metadata_for_draft = mock.MagicMock(return_value={})
    monkeypatch.setattr(dflash_module, "synchronize_tensors", lambda *a, **k: None)

    mask = _padding_mask_at_draft_forward(
        proposer,
        lambda: proposer._dummy_draft_forward(
            num_tokens=8, use_max_model_len=True, sync=False
        ),
        num_rows=8,
    )

    assert mask == [True] * 8


def test_build_draft_layer_metadata_rejects_an_unresolved_layer():
    """An unnamed draft layer must raise, not borrow another group's metadata.

    `chunk.attn_metadata` is the target's full per-layer dict, so falling back
    to an arbitrary entry can hand a draft layer a mamba group's block table —
    a different block size indexing different blocks. That corrupts the draft
    KV cache silently instead of failing.
    """
    proposer = _make_proposer(draft_tp=1)
    proposer.runner._draft_hbm_slot_lut = None
    named = mock.MagicMock()
    named.self_attn.attn.layer_name = "dummy_layer"
    unnamed = mock.MagicMock()
    unnamed.self_attn.attn.layer_name = "not_in_the_metadata"
    draft_model = SimpleNamespace(model=SimpleNamespace(layers=[named, unnamed]))
    proposer.draft_model = draft_model

    md = {"dummy_layer": SimpleNamespace(block_tables=None)}

    with pytest.raises(RuntimeError, match="not_in_the_metadata"):
        proposer._build_draft_layer_metadata(md)

    # The resolvable layer on its own comes back in layer order.
    draft_model.model.layers = [named]
    assert proposer._build_draft_layer_metadata(md) == (md["dummy_layer"],)


def test_dp_lockstep_run_dummy_draft():
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.draft_model = mock.MagicMock()
    proposer.runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        _dp_target_bucket=32,
        _dp_step_max_reqs=4,
        num_reqs_max_model_len=8,
    )
    proposer._dp_dummy_kv_update = mock.MagicMock()
    proposer._dp_dummy_forward = mock.MagicMock()

    proposer.run_dp_dummy_draft(num_chunks=2)

    assert proposer._dp_dummy_kv_update.call_count == 2
    assert proposer._dp_dummy_forward.call_count == 2


@pytest.mark.tpu_test
def test_prepare_dflash_inputs_dp_lockstep(device):
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    K = 3
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        device=device,
        num_tokens_paddings=[8, 16, 32],
        _dp_lockstep_enabled=lambda: True,
        _dp_step_max_reqs=4,
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
    )
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3], dtype=np.int32),
        position_ids=torch.tensor([10, 11, 12, 0], dtype=torch.int32, device=device),
    )
    next_tokens_device = torch.tensor(
        [[101, 102, 103, -1]], dtype=torch.int32, device=device
    )

    input_ids, position_ids, _ = proposer._prepare_dflash_inputs(
        chunk, next_tokens_device=next_tokens_device
    )

    # Coordinated reqs = 4 -> 4 * 4 = 16 tokens padded.
    assert input_ids.shape == (16,)
    assert position_ids.shape == (16,)


class _FakeMoERunner(torch.nn.Module):
    pass


def _lockstep_proposer(draft_model):
    """A replicated (tp=1) draft on an EP-DP lockstep runner: the only
    configuration where the gate depends on detecting MoE in the draft."""
    proposer = _make_proposer(draft_tp=1, target_tp=1)
    proposer.draft_model = draft_model
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: True)
    return proposer


def test_dp_lockstep_sharded_detects_moe_draft_without_protocol(monkeypatch):
    """The TPU DSV4/K3 drafts hold fused-MoE runners but do not implement
    vLLM's MixtureOfExperts protocol; a replicated such draft must still
    join the lockstep, or its EP all-to-alls hang against idle ranks."""
    import vllm.model_executor.layers.fused_moe as fused_moe

    monkeypatch.setattr(fused_moe, "MoERunner", _FakeMoERunner)
    moe_draft = torch.nn.Module()
    moe_draft.layer = torch.nn.Module()
    moe_draft.layer.experts = _FakeMoERunner()
    assert _lockstep_proposer(moe_draft)._dp_lockstep_sharded() is True

    dense_draft = torch.nn.Module()
    dense_draft.layer = torch.nn.Linear(2, 2)
    assert _lockstep_proposer(dense_draft)._dp_lockstep_sharded() is False


def test_dp_lockstep_sharded_off_without_lockstep():
    proposer = _make_proposer(draft_tp=1, target_tp=1)
    proposer.draft_model = mock.MagicMock()
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: False)
    assert proposer._dp_lockstep_sharded() is False


@pytest.mark.tpu_test
@pytest.mark.parametrize("builder", ["next_tokens", "seed"])
def test_compiled_input_builders_compile_no_program_per_request_count(device, builder):
    """The builders take the live request count as a device scalar, so one
    shape bucket is one program however many requests are live."""
    if device.type != "tpu":
        pytest.skip("needs the TPU compile cache")
    K, block, rows, padded_len = 5, 5, 32, 128
    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer._max_model_len = 9216
    proposer.mask_token_id = 7777
    # rows verify windows of 1 + K tokens; query_start_loc and positions.
    qsl = torch.arange(0, (rows + 1) * (1 + K), 1 + K, dtype=torch.int32).to(device)
    pos = torch.arange(rows * (1 + K), dtype=torch.int32).to(device)

    def run(num_reqs: int):
        nr = torch.tensor(num_reqs, dtype=torch.int32).to(device)
        if builder == "seed":
            seed = torch.ones(rows, dtype=torch.int32).to(device)
            return proposer._tpu_build_dflash_inputs_seed(
                seed, qsl, pos, nr, block, padded_len, 7777
            )
        next_tokens = torch.ones(rows, K + 1, dtype=torch.int32).to(device)
        draft_lengths = torch.full((rows,), K, dtype=torch.int32).to(device)
        return proposer._tpu_build_dflash_inputs_next_tokens(
            next_tokens,
            qsl,
            pos,
            draft_lengths,
            nr,
            block,
            padded_len,
            7777,
            INVALID_TOKEN_ID,
        )

    def programs() -> int:
        return len(torch.tpu._get_cache_stats().per_entry_stats)

    run(1)  # the first use of the shape may compile
    before = programs()
    for num_reqs in (2, 17, 32):
        run(num_reqs)
    assert programs() == before, (
        f"{builder} builder compiled a program per request count"
    )


def _bare_connector(cls, **attrs):
    """Instantiate a KV connector class without running __init__."""
    obj = cls.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def test_without_layerwise_kv_connector_hides_noop_and_multi_connectors(monkeypatch):
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPUConnector,
        TPURaidenConnector,
    )
    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    offload = _bare_connector(OffloadingConnector)
    raiden_offload = _bare_connector(TPURaidenOffloadingConnector)
    tpu_conn = _bare_connector(TPUConnector)
    raiden_conn = _bare_connector(TPURaidenConnector)
    pd_multi = _bare_connector(
        TPUMultiConnector, _connectors=[raiden_conn, raiden_offload]
    )
    nested_multi = _bare_connector(MultiConnector, _connectors=[pd_multi, offload])
    diamond_multi = _bare_connector(
        MultiConnector, _connectors=[raiden_conn, raiden_conn]
    )

    for agent in (
        offload,
        raiden_offload,
        tpu_conn,
        raiden_conn,
        pd_multi,
        nested_multi,
        diamond_multi,
    ):
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", agent)
        with dflash_module._without_layerwise_kv_connector():
            assert kv_transfer_state._KV_CONNECTOR_AGENT is None
        assert kv_transfer_state._KV_CONNECTOR_AGENT is agent

    # Restores agent on exception.
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", pd_multi)
    with (
        pytest.raises(RuntimeError, match="boom"),
        dflash_module._without_layerwise_kv_connector(),
    ):
        assert kv_transfer_state._KV_CONNECTOR_AGENT is None
        raise RuntimeError("boom")
    assert kv_transfer_state._KV_CONNECTOR_AGENT is pd_multi

    # None stays None.
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", None)
    with dflash_module._without_layerwise_kv_connector():
        assert kv_transfer_state._KV_CONNECTOR_AGENT is None
    assert kv_transfer_state._KV_CONNECTOR_AGENT is None


def test_without_layerwise_kv_connector_preserves_active_and_overridden_connectors(
    monkeypatch,
):
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPUConnector,
        TPURaidenConnector,
    )
    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )

    class _ActiveConnector:
        def wait_for_layer_load(self, layer_name: str) -> None:
            pass

        def save_kv_layer(self, *args, **kwargs) -> None:
            pass

    class _TPUWithLoad(TPUConnector):
        def wait_for_layer_load(self, layer_name: str) -> None:
            pass

    class _TPUWithSave(TPUConnector):
        def save_kv_layer(self, *args, **kwargs) -> None:
            pass

    class _OffloadWithLoad(OffloadingConnector):
        def wait_for_layer_load(self, layer_name: str) -> None:
            pass

    class _OffloadWithSave(OffloadingConnector):
        def save_kv_layer(self, *args, **kwargs) -> None:
            pass

    class _MultiWithLoad(MultiConnector):
        def wait_for_layer_load(self, layer_name: str) -> None:
            pass

    class _MultiWithSave(MultiConnector):
        def save_kv_layer(self, *args, **kwargs) -> None:
            pass

    raiden_conn = _bare_connector(TPURaidenConnector)
    active = _ActiveConnector()
    cyclic = _bare_connector(MultiConnector, _connectors=[])
    cyclic._connectors = [cyclic]
    bad_children = _bare_connector(MultiConnector, _connectors=None)

    for agent in (
        active,
        _bare_connector(_TPUWithLoad),
        _bare_connector(_TPUWithSave),
        _bare_connector(_OffloadWithLoad),
        _bare_connector(_OffloadWithSave),
        _bare_connector(_MultiWithLoad, _connectors=[raiden_conn]),
        _bare_connector(_MultiWithSave, _connectors=[raiden_conn]),
        _bare_connector(TPUMultiConnector, _connectors=[raiden_conn, active]),
        cyclic,
        bad_children,
    ):
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", agent)
        with dflash_module._without_layerwise_kv_connector():
            assert kv_transfer_state._KV_CONNECTOR_AGENT is agent
        assert kv_transfer_state._KV_CONNECTOR_AGENT is agent


def test_without_layerwise_kv_connector_avoids_dynamo_recompiles_for_pd_multi(
    monkeypatch,
):
    """Precompile (metadata=None), warmup (agent=None), normal serving
    (MultiKVConnectorMetadata), and composed-load serving
    (TPUMultiKVConnectorMetadata) must share one compiled Dynamo entry."""
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
    )
    from vllm.model_executor.layers.attention import attention as attn_mod
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_transfer_kv_layer,
    )

    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPURaidenConnector
    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
        TPUMultiKVConnectorMetadata,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    agent = _bare_connector(
        TPUMultiConnector,
        _connectors=[
            _bare_connector(TPURaidenConnector),
            _bare_connector(TPURaidenOffloadingConnector),
        ],
    )
    sentinel_md = SimpleNamespace()
    monkeypatch.setattr(
        attn_mod,
        "get_attention_context",
        lambda layer_name: (sentinel_md, None, None, None),
    )

    @maybe_transfer_kv_layer
    def fake_attn(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        return x + 1

    def _run_four_phases(*, hide: bool) -> int:
        compiles = 0

        def count_backend(gm, example_inputs):
            nonlocal compiles
            compiles += 1
            return gm

        @torch.compile(backend=count_backend, fullgraph=True, dynamic=False)
        def step(x: torch.Tensor) -> torch.Tensor:
            return fake_attn(x, "draft.0")

        x = torch.ones(4)
        phases = [
            (agent, None),
            (None, None),
            (agent, MultiKVConnectorMetadata(metadata=[])),
            (
                agent,
                TPUMultiKVConnectorMetadata(metadata=[], extra_async_recvs={"r": 1}),
            ),
        ]
        for cur_agent, meta in phases:
            monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", cur_agent)
            if cur_agent is not None:
                cur_agent._connector_metadata = meta
            ctx = (
                dflash_module._without_layerwise_kv_connector()
                if hide
                else dflash_module.contextlib.nullcontext()
            )
            with ctx:
                step(x)
        return compiles

    assert _run_four_phases(hide=True) == 1
    # Fault control: without hiding, all four connector/metadata states recompile.
    assert _run_four_phases(hide=False) == 4


def _make_prefill_skip_proposer(
    *,
    lut: np.ndarray | None,
    block_table_tensor: torch.Tensor,
    num_computed: np.ndarray,
    block_size: int = 128,
    dcp_size: int = 8,
    async_scheduling: bool = False,
    is_dspark_pd_producer: bool = False,
    dp_lockstep: bool = False,
):
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    proposer.vllm_config.scheduler_config = SimpleNamespace(
        async_scheduling=async_scheduling
    )
    bt = SimpleNamespace(
        block_size=block_size,
        get_cpu_tensor=lambda: block_table_tensor,
    )
    proposer.runner = SimpleNamespace(
        _draft_hbm_slot_lut=lut,
        _is_dspark_pd_producer=is_dspark_pd_producer,
        input_batch=SimpleNamespace(
            block_table=[bt],
            num_computed_tokens_cpu=num_computed,
        ),
        _dp_lockstep_enabled=lambda: dp_lockstep,
        _dp_step_num_chunks=1,
    )
    proposer._update_context_kv = mock.MagicMock(return_value=0)
    return proposer


def test_prepare_prefill_handoff_skips_zero_draft_slot_chunks():
    """Prefill chunks whose touched logical blocks all map to compact draft HBM
    slot 0 skip the draft context KV projection; chunks touching any block with
    lut[bid] > 0 still run."""
    # logical_block_tokens = 128 * 8 = 1024; request has 12 blocks (1..12),
    # only tail blocks 9..12 (cols 8..11) have non-zero draft HBM slots.
    lut = np.zeros(20, dtype=np.int32)
    lut[9:13] = np.array([1, 2, 3, 4], dtype=np.int32)
    bt = torch.arange(1, 13, dtype=torch.int32).unsqueeze(0)

    # Chunk 0: tokens [0, 8192) -> cols 0..7 -> bids 1..8 -> all lut == 0 -> SKIP.
    proposer = _make_prefill_skip_proposer(
        lut=lut,
        block_table_tensor=bt,
        num_computed=np.array([0], dtype=np.int32),
    )
    chunk_early = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 8192], dtype=np.int32),
        position_ids=torch.zeros(8192, dtype=torch.int32),
    )
    proposer.draft_chunks = [chunk_early]
    assert proposer.prepare_prefill_handoff() is False
    proposer._update_context_kv.assert_not_called()
    assert proposer._prefill_draft_kv_chunks_skipped == 1
    assert proposer._prefill_draft_kv_chunks_total == 1

    # Chunk 1: tokens [8192, 12288) -> cols 8..11 -> bids 9..12 -> lut > 0 -> RUN.
    proposer.runner.input_batch.num_computed_tokens_cpu = np.array(
        [8192], dtype=np.int32
    )
    chunk_tail = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 4096], dtype=np.int32),
        position_ids=torch.zeros(4096, dtype=torch.int32),
    )
    proposer.draft_chunks = [chunk_tail]
    assert proposer.prepare_prefill_handoff() is True
    proposer._update_context_kv.assert_called_once_with([chunk_tail])
    assert proposer._prefill_draft_kv_chunks_skipped == 1
    assert proposer._prefill_draft_kv_chunks_total == 2


def test_prepare_prefill_handoff_runs_if_any_req_in_chunk_touches_active_slot():
    """A multi-request chunk where one request touches only slot 0 and another
    touches a non-zero draft slot must NOT be skipped."""
    lut = np.zeros(20, dtype=np.int32)
    lut[15] = 7
    bt = torch.tensor(
        [
            [1, 2, 3, 4],
            [11, 12, 15, 16],
        ],
        dtype=torch.int32,
    )
    proposer = _make_prefill_skip_proposer(
        lut=lut,
        block_table_tensor=bt,
        num_computed=np.array([0, 2048], dtype=np.int32),
    )
    # Req 0 touches col 0 (bid 1 -> 0); Req 1 touches col 2 (bid 15 -> 7).
    chunk = _make_chunk(
        num_reqs=2,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 1024, 1536], dtype=np.int32),
        position_ids=torch.zeros(1536, dtype=torch.int32),
    )
    proposer.draft_chunks = [chunk]
    proposer.prepare_prefill_handoff()
    proposer._update_context_kv.assert_called_once_with([chunk])


def test_prepare_prefill_handoff_filters_multi_chunk_with_nonzero_start_index():
    """Multi-chunk prefill handoff selectively skips zero-slot chunks while
    honoring each chunk's `start_index` offset into `input_batch`."""
    lut = np.zeros(20, dtype=np.int32)
    lut[12] = 3
    bt = torch.tensor(
        [
            [1, 2, 3, 4],  # row 0: all zero-slot
            [11, 12, 13, 14],  # row 1: col 1 -> bid 12 -> active slot 3
        ],
        dtype=torch.int32,
    )
    proposer = _make_prefill_skip_proposer(
        lut=lut,
        block_table_tensor=bt,
        num_computed=np.array([0, 1024], dtype=np.int32),
    )
    chunk_zero = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 2048], dtype=np.int32),
        position_ids=torch.zeros(2048, dtype=torch.int32),
    )
    chunk_active = _make_chunk(
        num_reqs=1,
        start_index=1,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 1024], dtype=np.int32),
        position_ids=torch.zeros(1024, dtype=torch.int32),
    )
    chunk_empty_q = _make_chunk(
        num_reqs=1,
        start_index=1,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 0], dtype=np.int32),
        position_ids=torch.zeros(1, dtype=torch.int32),
    )
    chunk_zero_reqs = _make_chunk(
        num_reqs=0,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0], dtype=np.int32),
        position_ids=torch.zeros(1, dtype=torch.int32),
    )
    proposer.draft_chunks = [chunk_zero, chunk_active, chunk_empty_q, chunk_zero_reqs]
    proposer.prepare_prefill_handoff()
    proposer._update_context_kv.assert_called_once_with([chunk_active])
    assert proposer._prefill_draft_kv_chunks_skipped == 3
    assert proposer._prefill_draft_kv_chunks_total == 4


@pytest.mark.parametrize(
    "case",
    [
        "no_lut",
        "position_ids_override",
        "non_all_layout",
        "async_scheduling",
        "dp_lockstep",
        "col_out_of_bounds",
        "bid_out_of_bounds",
        "negative_bid",
        "negative_start_pos",
        "negative_q_len",
    ],
)
def test_prepare_prefill_handoff_fails_closed_on_unsafe_conditions(case):
    """Every safety boundary must fail closed (run `_update_context_kv`) rather
    than risk skipping a live draft KV write."""
    from vllm_torchtpu.layers.core.sequence_layout import SequenceLayoutKind

    lut = None if case == "no_lut" else np.zeros(10, dtype=np.int32)
    bt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    if case == "bid_out_of_bounds":
        bt = torch.tensor([[99, 2, 3, 4]], dtype=torch.int32)
    elif case == "negative_bid":
        bt = torch.tensor([[-1, 2, 3, 4]], dtype=torch.int32)
    num_computed = np.array(
        [
            5 * 1024
            if case == "col_out_of_bounds"
            else (-1 if case == "negative_start_pos" else 0)
        ],
        dtype=np.int32,
    )
    proposer = _make_prefill_skip_proposer(
        lut=lut,
        block_table_tensor=bt,
        num_computed=num_computed,
        async_scheduling=(case == "async_scheduling"),
        dp_lockstep=(case == "dp_lockstep"),
    )
    q_starts = (
        np.array([1024, 0], dtype=np.int32)
        if case == "negative_q_len"
        else np.array([0, 1024], dtype=np.int32)
    )
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=q_starts,
        position_ids=torch.zeros(1024, dtype=torch.int32),
    )
    if case == "position_ids_override":
        chunk.attn_ctx.position_ids_override = torch.zeros(1024, dtype=torch.int32)
    if case == "non_all_layout":
        chunk.sequence_layout_plan = SimpleNamespace(kind=SequenceLayoutKind.PARTIAL)
    proposer.draft_chunks = [chunk]
    assert proposer.prepare_prefill_handoff() is True
    proposer._update_context_kv.assert_called_once_with([chunk])


def test_prepare_prefill_handoff_async_producer_skips_zero_slot_chunks():
    """An async DSpark PD producer only runs deterministic prompt prefill, so
    compact draft zero-slot skipping stays enabled and returns False."""
    lut = np.zeros(10, dtype=np.int32)
    lut[8] = 2
    bt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32)
    proposer = _make_prefill_skip_proposer(
        lut=lut,
        block_table_tensor=bt,
        num_computed=np.array([0], dtype=np.int32),
        async_scheduling=True,
        is_dspark_pd_producer=True,
    )
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 4096], dtype=np.int32),
        position_ids=torch.zeros(4096, dtype=torch.int32),
    )
    proposer.draft_chunks = [chunk]
    assert proposer.prepare_prefill_handoff() is False
    proposer._update_context_kv.assert_not_called()

    # Tail chunk touching bid 8 (lut=2) still executes and returns True.
    proposer.runner.input_batch.num_computed_tokens_cpu = np.array(
        [7 * 1024], dtype=np.int32
    )
    chunk_tail = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array([0, 1024], dtype=np.int32),
        position_ids=torch.zeros(1024, dtype=torch.int32),
    )
    proposer.draft_chunks = [chunk_tail]
    assert proposer.prepare_prefill_handoff() is True
    proposer._update_context_kv.assert_called_once_with([chunk_tail])
