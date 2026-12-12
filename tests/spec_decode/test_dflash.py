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

import contextlib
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

from vllm_torchtpu import model_features
from vllm_torchtpu.layers.adapter import attention as attention_adapter
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.platforms.tpu_platform import _get_token_paddings
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode import utils as spec_decode_utils
from vllm_torchtpu.spec_decode.dflash import DFlashProposer, TpuContextKVFromAuxList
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
            decode_context_parallel_size=1,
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


@pytest.mark.parametrize(
    "draft_tp, target_tp, draft_filter",
    [
        (1, 8, False),
        (8, 8, True),
        (1, 1, True),
    ],
)
def test_replicated_draft_load_disables_ep_weight_filter(
    monkeypatch, draft_tp, target_tp, draft_filter
):
    """A draft replicated below target TP (draft_tp=1, target_tp>1) forces tp=1
    while parallel_config stays at target TP, so loading must disable
    enable_ep_weight_filter on the active draft config without mutating the
    target config. Sharded drafts and target_tp=1 drafts keep the filter."""
    proposer = _make_proposer(draft_tp=draft_tp, target_tp=target_tp)
    proposer.vllm_config.parallel_config.enable_ep_weight_filter = True
    proposer.vllm_config.load_config = object()
    active_config = [None]
    observed = {}

    @contextlib.contextmanager
    def _fake_set_current_vllm_config(cfg):
        prev = active_config[0]
        active_config[0] = cfg
        try:
            yield
        finally:
            active_config[0] = prev

    class _Loader:
        def load_model(self, *, vllm_config, model_config):
            observed["current_vllm_config"] = active_config[0]
            observed["arg_vllm_config"] = vllm_config
            return object()

    monkeypatch.setattr(dflash_module, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(
        dflash_module, "set_model_tag", lambda _tag: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module, "set_current_vllm_config", _fake_set_current_vllm_config
    )
    monkeypatch.setattr(
        dflash_module,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        dflash_module, "_force_draft_tp1", lambda: contextlib.nullcontext()
    )

    proposer._load_draft_model()

    # Both model loaders read enable_ep_weight_filter via get_current_vllm_config().
    assert observed["current_vllm_config"] is not None
    assert observed["current_vllm_config"] is observed["arg_vllm_config"]
    assert (
        observed["current_vllm_config"].parallel_config.enable_ep_weight_filter
        is draft_filter
    )
    assert proposer.vllm_config.parallel_config.enable_ep_weight_filter is True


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
        uses_mrope=False,
        _precompile_timed=mock.MagicMock(
            return_value=mock.MagicMock(
                __enter__=mock.MagicMock(return_value=None),
                __exit__=mock.MagicMock(return_value=False),
            )
        ),
    )
    proposer._dummy_precompute_and_update_kv_cache = mock.MagicMock()
    proposer._dummy_draft_forward = mock.MagicMock()
    proposer._dummy_sequential_token_positions = mock.MagicMock()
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
    assert all(
        call.kwargs["warmup"] is True
        for call in proposer._dummy_draft_forward.call_args_list
    )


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


@pytest.mark.parametrize("uses_mrope", [False, True])
def test_precompile_warms_sequential_token_positions_for_mrope(uses_mrope):
    """M-RoPE targets warm the sequence-position program at every target
    bucket and both request buckets; 1-D targets never run it."""
    proposer = _make_precompile_proposer([16, 32], num_reqs_max_model_len=4)
    runner = proposer.runner
    runner.uses_mrope = uses_mrope
    runner.most_model_len = 1024
    runner.num_reqs_most_model_len = 8
    runner.num_blocks_per_most_len_req = 2

    proposer.precompile()

    warmed = sorted(
        (call.kwargs["num_tokens"], call.kwargs["num_reqs"], call.kwargs["sync"])
        for call in proposer._dummy_sequential_token_positions.call_args_list
    )
    expected = [(16, 4, True), (16, 8, True), (32, 4, True), (32, 8, True)]
    assert warmed == (expected if uses_mrope else [])


def test_dummy_sequential_token_positions_matches_the_real_shapes():
    """The dummy pass feeds the runner's query_start_loc / seq_lens dtypes at
    the request bucket's lengths, as a real M-RoPE chunk does."""
    proposer = _make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        query_start_loc_cpu=torch.zeros(9, dtype=torch.int32),
        seq_lens_cpu=torch.zeros(8, dtype=torch.int32),
    )
    out = torch.zeros(16, dtype=torch.int32)
    proposer._tpu_sequential_token_positions = mock.MagicMock(return_value=out)

    with mock.patch.object(dflash_module, "synchronize_tensors") as sync:
        proposer._dummy_sequential_token_positions(num_tokens=16, num_reqs=4, sync=True)

    query_start_loc, seq_lens, num_tokens = (
        proposer._tpu_sequential_token_positions.call_args.args
    )
    assert (query_start_loc.shape, query_start_loc.dtype) == ((5,), torch.int32)
    assert (seq_lens.shape, seq_lens.dtype) == ((4,), torch.int32)
    assert num_tokens == 16
    sync.assert_called_once_with(out, wait=True)


@pytest.mark.parametrize(
    ("num_tokens_paddings", "num_reqs_max_model_len", "buckets"),
    [
        # The sub-block bucket drops out; a full chunk rounds up to 512.
        ([1, 8, 16, 512], 8, [8, 16, 512]),
        # The draft-only bucket past the largest target bucket stays.
        ([16, 32, 64], 16, [16, 32, 64, 128]),
    ],
)
def test_draft_forward_buckets_are_the_ones_precompile_warms(
    num_tokens_paddings, num_reqs_max_model_len, buckets
):
    proposer = _make_precompile_proposer(num_tokens_paddings, num_reqs_max_model_len)

    assert proposer.draft_forward_buckets() == buckets
    proposer.precompile()
    _, draft_sizes = _precompiled_sizes(proposer)
    assert draft_sizes == buckets


def test_profile_draft_ms_keeps_the_faster_run(monkeypatch):
    proposer = _make_precompile_proposer([16, 32, 64], num_reqs_max_model_len=4)
    draft_forward = mock.MagicMock()
    proposer._dummy_draft_forward = draft_forward
    # A 10 ms run that compiles, then a 4 ms one.
    clock = iter([0.0, 0.010, 1.0, 1.004])
    monkeypatch.setattr(
        dflash_module, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )

    assert proposer.profile_draft_ms(32) == pytest.approx(4.0)
    calls = draft_forward.call_args_list
    assert [(c.args, c.kwargs) for c in calls] == [
        ((32,), {"use_max_model_len": True, "sync": True})
    ] * 2


# Matches _make_precompile_proposer (K=7, block_size 8).
NUM_SPEC_TOKENS = 7


def _spec_config(method: str) -> SpeculativeConfig:
    """A real SpeculativeConfig for ``method`` without loading a drafter."""
    spec = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=NUM_SPEC_TOKENS,
        prompt_lookup_max=3,
        prompt_lookup_min=1,
    )
    spec.method = method
    spec.parallel_drafting = True
    return spec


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
    ("method", "expected_prefill"),
    [
        # TPU block drafter: vLLM charges it no drafting slots.
        ("dspark", 40),
        # A draft model has no TPU block drafter and keeps vLLM's one-slot
        # charge for its unsliced input token.
        ("draft_model", 40 - 1),
    ],
)
def test_tpu_block_drafter_slots_go_to_prefill(method, expected_prefill):
    scheduler = _build_scheduler(max_num_batched_tokens=40, method=method)
    _add_request(scheduler, "prefill", 96)

    assert scheduler.schedule().num_scheduled_tokens == {"prefill": expected_prefill}


def test_uncharged_draft_stays_in_precompiled_buckets():
    """Without the charge a step's draft outgrows the token budget.

    Each scheduled request drafts a full block however few tokens it was
    scheduled, so short requests plus one cut off by the budget draft more
    tokens than max_num_batched_tokens. DFlash must still pad that draft to a
    bucket precompile warmed.
    """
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


class _AuxListDrafter(TpuContextKVFromAuxList):
    def __init__(self, result):
        self.model = SimpleNamespace()
        self.result = result
        self.calls = []

    def tpu_precompute_and_store_context_kv(
        self, hidden_states, positions, draft_md_tuple
    ):
        self.calls.append((hidden_states, positions, draft_md_tuple))
        return self.result


@pytest.mark.parametrize("container", [list, tuple])
def test_tpu_precompute_context_kv_passes_aux_list_to_opted_in_drafter(container):
    proposer = _make_proposer(draft_tp=1)
    aux = container([torch.randn(3, 8), torch.randn(3, 8)])
    positions = torch.arange(3)
    metadata = (SimpleNamespace(),)
    expected = torch.randn(3, 4)
    drafter = _AuxListDrafter(expected)
    proposer.draft_model = drafter

    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    result = fn_eager(proposer, aux, positions, metadata)

    assert result is expected
    [(hidden_states, got_positions, got_metadata)] = drafter.calls
    assert isinstance(hidden_states, list)
    assert len(hidden_states) == 2
    assert all(h is a for h, a in zip(hidden_states, aux, strict=True))
    assert got_positions is positions
    assert got_metadata is metadata


def test_tpu_precompute_context_kv_wraps_single_tensor_for_opted_in_drafter():
    proposer = _make_proposer(draft_tp=1)
    hidden = torch.randn(3, 8)
    positions = torch.arange(3)
    metadata = (SimpleNamespace(),)
    expected = torch.randn(3, 4)
    drafter = _AuxListDrafter(expected)
    proposer.draft_model = drafter

    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    result = fn_eager(proposer, hidden, positions, metadata)

    assert result is expected
    [(hidden_states, _, _)] = drafter.calls
    assert isinstance(hidden_states, list)
    assert len(hidden_states) == 1 and hidden_states[0] is hidden


def test_tpu_precompute_context_kv_concatenates_aux_for_other_drafters():
    proposer = _make_proposer(draft_tp=1)
    aux = [torch.randn(3, 8), torch.randn(3, 8)]
    positions = torch.arange(3)
    metadata = (SimpleNamespace(),)
    expected = torch.randn(3, 4)
    tpu_hook = mock.Mock(return_value=expected)
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(), tpu_precompute_and_store_context_kv=tpu_hook
    )

    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    result = fn_eager(proposer, aux, positions, metadata)

    assert result is expected
    tpu_hook.assert_called_once()
    (hidden_states, got_positions, got_metadata) = tpu_hook.call_args.args
    assert torch.equal(hidden_states, torch.cat(aux, dim=-1))
    assert got_positions is positions
    assert got_metadata is metadata


@pytest.mark.parametrize("has_kernel", [True, False], ids=["kv_update_only", "full"])
def test_context_kv_update_uses_kv_update_only_where_the_kernel_has_it(has_kernel):
    # The context-KV update only needs the cache write; a layer whose kernel
    # was built without kv_update_only runs a normal forward instead.
    nkv, hd, num_ctx = 2, 8, 3
    proposer = _make_proposer(draft_tp=1)
    impl = attention_adapter.PallasAttentionBackendImpl.__new__(
        attention_adapter.PallasAttentionBackendImpl
    )
    impl.has_kv_update_only_kernel = has_kernel
    impl.forward = mock.MagicMock()
    self_attn = SimpleNamespace(
        head_dim=hd,
        num_kv_heads=nkv,
        num_heads=nkv,
        rotary_emb=lambda positions, q, k: (q, k),
        attn=SimpleNamespace(impl=impl, kv_cache=torch.empty(0)),
    )
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=self_attn)],
            _fused_kv_weight=torch.randn(2 * nkv * hd, 16),
            _fused_kv_bias=None,
        )
    )

    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    fn_eager(proposer, torch.randn(num_ctx, 16), torch.arange(num_ctx), (None,))

    impl.forward.assert_called_once()
    kwargs = impl.forward.call_args.kwargs
    assert kwargs.get("kv_update_only", False) is has_kernel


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


def _mrope_positions(first_axis: list[int], device) -> torch.Tensor:
    """[3, N] M-RoPE positions whose axes all differ from the sequence index."""
    t = torch.tensor(first_axis, dtype=torch.int32, device=device)
    return torch.stack([t, t + 100, t + 200], dim=0)


@pytest.mark.tpu_test
def test_sequential_token_positions(device):
    """Per-token sequence indices from seq_lens / query_start_loc."""
    proposer = _make_proposer(draft_tp=1)
    # Two live requests (3 and 2 tokens) and two padded request rows whose
    # seq_lens are left over from an earlier batch (the runner only writes
    # live rows); padding tokens must still get position 0.
    query_start_loc = torch.tensor([0, 3, 5, 5, 5], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([13, 42, 2047, 2047], dtype=torch.int32, device=device)

    positions = proposer._tpu_sequential_token_positions(query_start_loc, seq_lens, 8)

    assert positions.shape == (8,)
    assert positions.dtype == torch.int32
    assert positions.cpu().tolist() == [10, 11, 12, 40, 41, 0, 0, 0]


def test_draft_token_positions_computed_once_per_chunk():
    """The context-KV update and the query-block build of one step share the
    chunk's sequence positions instead of dispatching the program twice."""
    device = torch.device("cpu")
    proposer = _make_proposer(draft_tp=1)
    out = torch.arange(6, dtype=torch.int32)
    proposer._tpu_sequential_token_positions = mock.MagicMock(return_value=out)
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 6], dtype=np.int32),
        position_ids=_mrope_positions([0, 1, 2, 2, 2, 3], device),
        seq_lens=torch.tensor([6], dtype=torch.int32, device=device),
    )

    first = proposer._draft_token_positions(chunk)
    second = proposer._draft_token_positions(chunk)

    assert first is out and second is out
    assert chunk.sequence_positions is out
    proposer._tpu_sequential_token_positions.assert_called_once()


@pytest.mark.tpu_test
def test_update_draft_kv_cache_from_target_mrope_uses_sequence_index(device):
    """An M-RoPE target's context KV is written at sequence indices, not at
    its (image-compressed) first M-RoPE axis."""
    proposer = _make_proposer(draft_tp=1)
    proposer._tpu_precompute_and_update_kv_cache = mock.MagicMock()
    proposer._build_draft_layer_metadata = mock.MagicMock(return_value=())
    proposer.runner = SimpleNamespace(device=device, mesh=None)
    # Prefill of 6 tokens; tokens 2..4 are one image sharing temporal pos 2.
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 6], dtype=np.int32),
        position_ids=_mrope_positions([0, 1, 2, 2, 2, 3], device),
        aux_hidden_states=[torch.zeros((6, 32), dtype=torch.float32, device=device)],
        seq_lens=torch.tensor([6], dtype=torch.int32, device=device),
    )

    proposer._update_draft_kv_cache_from_target(chunk)

    positions = proposer._tpu_precompute_and_update_kv_cache.call_args.args[1]
    assert positions.cpu().tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.tpu_test
def test_prepare_dflash_inputs_mrope_uses_sequence_index(device):
    """The query block of an M-RoPE target starts after the request's last
    sequence index, whatever its M-RoPE axes say."""
    proposer = _make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        device=device,
        num_tokens_paddings=[8, 16, 32],
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    # Sequence indices [10, 11, 12] and [40, 41]; the first M-RoPE axis lags
    # them, as it does after an image.
    chunk = _make_chunk(
        num_reqs=2,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        position_ids=_mrope_positions([4, 5, 6, 20, 21, 0, 0, 0], device),
        seq_lens=torch.tensor([13, 42], dtype=torch.int32, device=device),
    )
    next_tokens_device = torch.tensor(
        [[101, 102, 103, -1], [201, 202, -1, -1]], dtype=torch.int32, device=device
    )

    input_ids, position_ids, seq_lens = proposer._prepare_dflash_inputs(
        chunk, next_tokens_device=next_tokens_device
    )

    assert input_ids.cpu().tolist() == [103, 0, 0, 0, 202, 0, 0, 0]
    assert position_ids.cpu().tolist() == [13, 14, 15, 16, 42, 43, 44, 45]
    assert seq_lens.cpu()[:2].tolist() == [17, 46]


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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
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


def test_dummy_draft_forward_inputs_reach_device_without_blocking(
    monkeypatch, h2d_copies
):
    """Idle and padding EP-DP ranks run the dummy draft forward every step: its
    host-built inputs reach the device without blocking, so the host does not
    wait for the device's queued work."""
    copies = h2d_copies("vllm_torchtpu/spec_decode/dflash.py")
    test_dummy_draft_forward_marks_all_rows_padding(monkeypatch)
    assert copies.blocking == []
    assert copies.non_blocking == []
    assert copies.staged


def test_dummy_kv_update_names_its_one_request():
    """Row 0 holds every dummy token, so the distribution names one request;
    naming `num_reqs` would point RPA at rows past the ones a small token
    bucket keeps."""
    proposer = _make_proposer(draft_tp=1)
    proposer.vllm_config.model_config.get_hidden_size = lambda: 4
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty(1, 1)))
    )

    _, md = proposer._dummy_kv_update_inputs(num_tokens=8, num_reqs=16, num_blocks=4)

    assert md.request_distribution.tolist() == [0, 0, 1]


def test_build_draft_layer_metadata_rejects_an_unresolved_layer():
    """An unnamed draft layer must raise, not borrow another group's metadata.

    `chunk.attn_metadata` is the target's full per-layer dict, so falling back
    to an arbitrary entry can hand a draft layer a mamba group's block table —
    a different block size indexing different blocks. That corrupts the draft
    KV cache silently instead of failing.
    """
    proposer = _make_proposer(draft_tp=1)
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


@pytest.mark.tpu_test
def test_sequential_token_positions_reuses_the_precompiled_program(device):
    """Real M-RoPE chunks at a warmed (token, request) bucket compile nothing.

    precompile warms `_tpu_sequential_token_positions` through
    `_dummy_sequential_token_positions`; serving then calls it with the live
    request count, scheduled lengths and seq_lens of each step at the same
    bucket, which must reuse that program.
    """
    num_tokens, num_reqs = 32, 8
    proposer = _make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(
        device=device,
        query_start_loc_cpu=torch.zeros(num_reqs + 1, dtype=torch.int32),
        seq_lens_cpu=torch.zeros(num_reqs, dtype=torch.int32),
    )

    def programs() -> int:
        return len(torch.tpu._get_cache_stats().per_entry_stats)

    proposer._dummy_sequential_token_positions(
        num_tokens=num_tokens, num_reqs=num_reqs, sync=True
    )
    before = programs()
    # (scheduled tokens per live request, computed tokens before this step):
    # one prefill, a mixed prefill + decode step, and a full decode batch.
    steps = [([20], [0]), ([1, 1, 12], [40, 7, 0]), ([2] * num_reqs, [9] * num_reqs)]
    for scheduled, computed in steps:
        live = len(scheduled)
        qsl = np.zeros(num_reqs + 1, dtype=np.int32)
        qsl[1 : live + 1] = np.cumsum(scheduled)
        qsl[live + 1 :] = qsl[live]  # padded requests repeat the last end
        seq_lens = np.zeros(num_reqs, dtype=np.int32)
        seq_lens[:live] = np.array(computed) + np.array(scheduled)

        positions = proposer._tpu_sequential_token_positions(
            torch.from_numpy(qsl).to(device),
            torch.from_numpy(seq_lens).to(device),
            num_tokens,
        )

        expected = np.concatenate(
            [np.arange(c, c + s) for s, c in zip(scheduled, computed)]
        )
        assert positions.cpu().numpy()[: qsl[live]].tolist() == expected.tolist()
    assert programs() == before, (
        "_tpu_sequential_token_positions compiled a program after precompile"
    )


def _fake_attn_impl(
    cls,
    decode_query_size,
    *,
    kernel_entry=None,
    built=True,
    chunk_prefill_size=None,
    head_size=128,
):
    # The fields `fixed_length_stage` reads, as `initialize_kernel` leaves them.
    impl = cls.__new__(cls)
    impl.decode_query_size = decode_query_size
    impl.rpa_kernel = object() if built else None
    impl.chunk_prefill_size = chunk_prefill_size
    impl.head_size = head_size
    impl._pcp_streaming = False
    if kernel_entry is not None:
        impl._kernel_entry = kernel_entry
    return impl


def _set_draft_impls(proposer, impls):
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=impl)))
        for impl in impls
    ]
    proposer.draft_model = SimpleNamespace(model=SimpleNamespace(layers=layers))


def _batched(decode_query_size, **kwargs):
    return _fake_attn_impl(
        attention_adapter.PallasBatchedRPAAttentionBackendImpl,
        decode_query_size,
        **kwargs,
    )


def test_draft_forward_takes_decode_stage_on_batched_rpa():
    proposer = _make_proposer()  # K = 4, so 5 queries per request.
    assert proposer.block_size == 5
    _set_draft_impls(proposer, [_batched(5), _batched(5)])
    qsl, rd = proposer._get_static_attn_tensors(3)
    assert qsl.tolist() == [0, 5, 10, 15]
    assert rd.tolist() == [3, 3, 3]


@pytest.mark.parametrize(
    "impls",
    [
        # RPA v3: its DECODE stage takes one query per request.
        [_fake_attn_impl(attention_adapter.PallasAttentionBackendImpl, 1)],
        # One RPA v3 (e.g. hd64-rerouted) layer is enough to keep MIXED.
        [_batched(5), _fake_attn_impl(attention_adapter.PallasAttentionBackendImpl, 1)],
        # Replicated draft: the runner moves it to the local RPA v3 kernel.
        [_batched(1, kernel_entry=attention_adapter._pallas_rpa_kernel_local)],
        # DECODE tile narrower or wider than the draft block (e.g. dense-layout
        # DSpark, whose block is K).
        [_batched(4)],
        [_batched(6)],
        # DCP builds separate kernels and no layer-major one.
        [_batched(5, built=False)],
        [],
    ],
    ids=[
        "rpa_v3",
        "one_rpa_v3_layer",
        "replicated_local",
        "narrow_tile",
        "wide_tile",
        "no_layer_major_kernel",
        "no_layers",
    ],
)
def test_draft_forward_stays_mixed_without_a_matching_decode_tile(impls):
    proposer = _make_proposer()
    _set_draft_impls(proposer, impls)
    assert proposer._draft_fixed_length_stage() is None
    _, rd = proposer._get_static_attn_tensors(3)
    assert rd.tolist() == [0, 0, 3]


def test_draft_forward_stays_mixed_without_a_loaded_draft_model():
    # Stage routing is an optimization: with no draft model loaded (e.g. a
    # proposer driven directly in tests), the draft forward keeps MIXED.
    proposer = _make_proposer()
    assert proposer.draft_model is None
    _, rd = proposer._get_static_attn_tensors(3)
    assert rd.tolist() == [0, 0, 3]


def _v3(chunk_prefill_size, **kwargs):
    return _fake_attn_impl(
        attention_adapter.PallasAttentionBackendImpl,
        1,
        chunk_prefill_size=chunk_prefill_size,
        **kwargs,
    )


@pytest.mark.parametrize(
    "impls",
    [
        [_v3(5), _v3(5)],
        # hd64 layers: the RPA v3 entries pass the size to the hd64 kernel.
        [_v3(5, head_size=64), _v3(5)],
        # The runner rebinds a replicated draft to the local RPA v3 kernel.
        [
            _batched(
                1,
                kernel_entry=attention_adapter._pallas_rpa_kernel_local,
                chunk_prefill_size=5,
            )
        ],
    ],
    ids=["v3_sharded", "hd64", "replicated_local"],
)
def test_draft_forward_takes_prefill_stage(impls):
    proposer = _make_proposer()  # K = 4, so 5 queries per request.
    _set_draft_impls(proposer, impls)
    assert proposer._draft_fixed_length_stage() == "prefill"
    _, rd = proposer._get_static_attn_tensors(3)
    assert rd.tolist() == [0, 3, 3]


@pytest.mark.parametrize(
    "impls",
    [
        # The kernel was built without the stage: RPA v3 would skip the rows.
        [_v3(None)],
        # Built with a stage of the wrong length.
        [_v3(4)],
        [_v3(6)],
        # One layer without the stage is enough to keep MIXED.
        [_v3(5), _v3(None)],
        [_v3(5, built=False)],
        # A layer that wants DECODE next to one that wants PREFILL.
        [_batched(5), _v3(5)],
    ],
    ids=[
        "not_built",
        "short_stage",
        "long_stage",
        "one_layer_without",
        "no_layer_major_kernel",
        "decode_and_prefill_mix",
    ],
)
def test_draft_forward_stays_mixed_without_a_matching_prefill_stage(impls):
    proposer = _make_proposer()
    _set_draft_impls(proposer, impls)
    _, rd = proposer._get_static_attn_tensors(3)
    assert rd.tolist() == [0, 0, 3]


@pytest.mark.parametrize(
    "verify_len, stage_size, draft_dist",
    [(None, 5, [0, 3, 3]), (5, 5, [0, 3, 3]), (6, 6, [0, 0, 3])],
    ids=["no_static_verify", "verify_len_matches_block", "verify_len_differs"],
)
def test_load_model_sets_the_prefill_stage_before_initialize_kernel(
    monkeypatch, verify_len, stage_size, draft_dist
):
    # The context-KV update runs the draft kernels on the target's verify
    # metadata, whose PREFILL segment then holds the verify windows: the stage
    # takes their length, and the one-block draft forward falls back to MIXED
    # when the lengths differ.
    monkeypatch.setattr(dflash_module, "static_verify_q_len", lambda _: verify_len)
    proposer = _make_proposer()  # K = 4, so 5 queries per request.
    draft, target = _make_vocab_models()
    impl = _v3(None, built=False)
    seen = {}

    def initialize_kernel(_layer):
        seen["chunk_prefill_size"] = impl.chunk_prefill_size
        seen["kv_update_only_requested"] = impl.kv_update_only_requested
        impl.rpa_kernel = object()

    impl.initialize_kernel = initialize_kernel
    attn = SimpleNamespace(impl=impl)
    draft.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=attn))]
    draft.get_draft_attn_causal = lambda: [False]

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

    assert seen == {"chunk_prefill_size": stage_size, "kv_update_only_requested": True}
    assert impl.use_causal_mask is False
    _, rd = proposer._get_static_attn_tensors(3)
    assert rd.tolist() == draft_dist


def test_default_draft_forward_hook_calls_compiled_program():
    proposer = object.__new__(DFlashProposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    proposer._query_block_size = lambda k: k + 1
    outputs = (torch.zeros(2, 3), torch.ones(4))
    events: list[str] = []
    proposer._dflash_forward_and_sample = mock.MagicMock(
        side_effect=lambda *a: (events.append("call"), outputs)[1]
    )
    ids, positions = torch.arange(8), torch.arange(8)

    @contextlib.contextmanager
    def _recording_context():
        events.append("enter")
        yield
        events.append("exit")

    for chunk in (None, SimpleNamespace(start_index=1, num_reqs=2)):
        events.clear()
        out = proposer._draft_forward(_recording_context, ids, positions, chunk)
        assert out is outputs
        assert events == ["enter", "call", "exit"]
        proposer._dflash_forward_and_sample.assert_called_with(ids, positions, 4)


def test_make_draft_sampling_inputs_uses_zeros_on_warmup():
    gen = torch.Generator().manual_seed(11)
    proposer = object.__new__(DFlashProposer)
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _get_sampling_generator=lambda: gen,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor(
                [0.9, 0.0, 1e-6, 0.7], dtype=torch.float32
            )
        ),
    )

    state_before = gen.get_state()
    warmup_temps, warmup_u = proposer._make_draft_sampling_inputs(
        rows=4, chunk=None, noise_shape=(3, 4, 5)
    )
    assert torch.equal(gen.get_state(), state_before)
    assert torch.equal(warmup_temps, torch.zeros(4, dtype=torch.float32))
    assert torch.equal(warmup_u, torch.zeros(3, 4, 5, dtype=torch.float32))

    chunk = SimpleNamespace(start_index=1, num_reqs=2)
    live_temps, live_u = proposer._make_draft_sampling_inputs(
        rows=4, chunk=chunk, noise_shape=(3, 4, 5)
    )
    assert not torch.equal(gen.get_state(), state_before)
    assert live_u.shape == (3, 4, 5)
    assert torch.equal(live_temps, torch.tensor([0.0, 1e-6, 0.0, 0.0]))

    chunk2 = SimpleNamespace(start_index=2, num_reqs=2)
    live_temps2, _ = proposer._make_draft_sampling_inputs(
        rows=4, chunk=chunk2, noise_shape=(3, 4, 5)
    )
    assert torch.equal(live_temps2, torch.tensor([1e-6, 0.7, 0.0, 0.0]))


@pytest.mark.parametrize("own_config", [False, True])
def test_draft_load_uses_own_model_config_and_compile_sizes(monkeypatch, own_config):
    """With draft_own_model_config (and draft_request_row_buckets), the draft
    is built under its own model config and compiles the draft row buckets."""
    if own_config:
        monkeypatch.setattr(
            model_features,
            "_current",
            model_features.SharedFeatures(
                draft_own_model_config=True, draft_request_row_buckets=True
            ),
        )
    proposer = _make_proposer()
    proposer.runner = SimpleNamespace(
        mesh=object(),
        num_tokens_paddings=[288, 2048],
        num_reqs_paddings=[8, 16, 32, 48],
        num_reqs_max_model_len=48,
        num_reqs_most_model_len=None,
    )
    proposer.vllm_config.load_config = object()
    target = proposer.vllm_config.compilation_config
    target.compile_sizes = [288, 2048]
    target_model_config = proposer.vllm_config.model_config
    with (
        mock.patch.object(dflash_module, "get_model_loader") as get_loader,
        mock.patch.object(dflash_module, "set_model_tag"),
        mock.patch.object(dflash_module, "set_vllm_model_wrapper_context"),
        mock.patch.object(dflash_module, "set_current_vllm_config"),
        mock.patch.object(dflash_module, "_force_draft_tp1"),
    ):
        proposer._load_draft_model()
    kwargs = get_loader.return_value.load_model.call_args.kwargs
    loaded = kwargs["vllm_config"]
    assert proposer.vllm_config.model_config is target_model_config
    assert target.compile_sizes == [288, 2048]
    if not own_config:
        assert loaded.model_config is target_model_config
        assert loaded.compilation_config is target
        return
    assert loaded.model_config is kwargs["model_config"]
    assert loaded.model_config.runner_type == "draft"
    assert loaded.compilation_config is not target
    # Five query rows per request (1 anchor + K=4) at each request bucket.
    assert loaded.compilation_config.compile_sizes == [40, 80, 160, 240]
    assert (
        loaded.compilation_config.static_forward_context
        is target.static_forward_context
    )


def test_dp_lockstep_pairs_a_draft_that_declares_it():
    """A draft model may declare `requires_dp_collective_pairing`."""
    proposer = _make_proposer(draft_tp=1, target_tp=1)
    proposer.draft_model = SimpleNamespace(
        requires_dp_collective_pairing=True, modules=lambda: iter(())
    )
    proposer._draft_has_moe_cache = None
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: True)
    assert proposer._dp_lockstep_sharded() is True
