# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.spec_decode.dspark import DSparkProposer


class _FakeHFConfig:
    """to_dict() reflects attribute writes, like a transformers config."""

    def __init__(self, d):
        self._d = dict(d)

    def to_dict(self):
        out = dict(self._d)
        if hasattr(self, "dflash_config"):
            out["dflash_config"] = self.dflash_config
        return out


def _make_proposer(
    hf_dict,
    num_speculative_tokens=4,
    *,
    target_tp=1,
    draft_tp=1,
    **spec_fields,
):
    # The vLLM 0.29 drafting fields at their defaults; tests override them.
    fields = dict(
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        dspark_draft_topk=None,
    )
    fields.update(spec_fields)
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(hf_config=_FakeHFConfig(hf_dict)),
        **fields,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn": mock.MagicMock(),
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
    return DSparkProposer(runner=runner, vllm_config=vllm_config)


_LAYER_IDS = {"dspark_target_layer_ids": [1, 15, 30]}


def test_noise_resolution_and_dense_block():
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "dspark_block_size": 4,
            **_LAYER_IDS,
        }
    )
    assert p.mask_token_id == 7
    assert p.sample_from_anchor
    assert p._query_block_size(4) == 4
    # propose() sizes the query block via this property, so the dense
    # override must reach it (K slots, not DFlash's 1 + K).
    assert p.block_size == 4


def test_bonus_anchor_keeps_dflash_layout():
    p = _make_proposer(
        {
            "mask_token_id": 5,
            "sample_from_anchor": False,
            **_LAYER_IDS,
        }
    )
    assert not p.sample_from_anchor
    assert p._query_block_size(4) == 5
    assert p.block_size == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("draft_sample_method", "invalid"),
        ("enable_adaptive_verification", True),
        ("dspark_draft_topk", 8),
    ],
)
def test_rejects_unsupported_drafting_options(field, value):
    with pytest.raises(ValueError, match="does not support"):
        _make_proposer(
            {
                "dspark_noise_token_id": 7,
                "dspark_block_size": 4,
                **_LAYER_IDS,
            },
            **{field: value},
        )


def test_block_size_guard():
    with pytest.raises(ValueError, match="block size"):
        _make_proposer(
            {
                "dspark_noise_token_id": 7,
                "dspark_block_size": 7,
                **_LAYER_IDS,
            },
            num_speculative_tokens=4,
        )


def test_missing_noise_token():
    with pytest.raises(ValueError, match="noise/mask token"):
        _make_proposer({})


def test_missing_target_layer_ids():
    with pytest.raises(ValueError, match="target layer ids"):
        _make_proposer({"dspark_noise_token_id": 7})


def test_target_layer_id_resolution_chain():
    # Aux ids (target + 1) take precedence and are shifted back down.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "eagle_aux_hidden_state_layer_ids": [2, 16, 31],
            "dspark_target_layer_ids": [9, 9, 9],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [1, 15, 30]

    # Dense-checkpoint spelling.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "target_layer_ids": [3, 7],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [3, 7]

    # An explicit dflash_config wins unchanged.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "dflash_config": {"target_layer_ids": [4, 8]},
            "dspark_target_layer_ids": [9, 9],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [4, 8]


def test_no_forced_embedding_sharing():
    # A reduced-vocab DSpark draft owns its lm_head; load_model must honor
    # has_own_embed_tokens / has_own_lm_head instead of force-sharing.
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    assert p._force_share_target_embeddings is False


@pytest.mark.parametrize(
    "model_type,layer_fields,expected",
    [
        ("deepseek_v41", {"dspark_target_layer_ids": [37, 38, 39]}, [37, 38, 39]),
        (
            "deepseek_v41",
            {"eagle_aux_hidden_state_layer_ids": [38, 39, 40]},
            [38, 39, 40],
        ),
        ("qwen3", {"dspark_target_layer_ids": [1, 15, 30]}, [2, 16, 31]),
        (
            "qwen3",
            {"eagle_aux_hidden_state_layer_ids": [2, 16, 31]},
            [2, 16, 31],
        ),
    ],
)
def test_target_aux_capture_layer_mapping(model_type, layer_fields, expected):
    p = _make_proposer(
        {"model_type": model_type, "dspark_noise_token_id": 7, **layer_fields}
    )
    assert p._target_aux_layer_ids() == expected


@pytest.mark.parametrize("target_buckets", [[2048], [128, 2048], [288, 2048]])
@pytest.mark.parametrize(
    "max_reqs,most_reqs,expected",
    [
        (1, None, [5]),
        (8, None, [40]),
        (48, None, [40, 80, 160, 240]),
        (20, 48, [40, 80, 160, 240]),
    ],
)
def test_draft_query_buckets_are_independent_of_target(
    target_buckets, max_reqs, most_reqs, expected
):
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS}, num_speculative_tokens=5
    )
    capacity = max(max_reqs, most_reqs or 0)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=target_buckets,
        num_reqs_paddings=[min(n, capacity) for n in (8, 16, 32, 48)],
        num_reqs_max_model_len=max_reqs,
        num_reqs_most_model_len=most_reqs,
        _dp_step_max_reqs=capacity,
    )
    assert proposer._draft_token_paddings() == expected
    assert proposer._get_padded_len(5) == expected[0]
    assert proposer._dp_draft_bucket() == capacity * 5
    with pytest.raises(ValueError, match="exceed the request capacity"):
        proposer._get_padded_len(capacity * 5 + 1)


def test_draft_precompile_keeps_context_kv_on_target_buckets():
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS}, num_speculative_tokens=5
    )
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[2048],
        num_reqs_paddings=[8],
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        most_model_len=None,
        max_num_blocks_per_req=4,
        _precompile_timed=mock.MagicMock(),
    )
    proposer.draft_model = object()
    proposer._dummy_precompute_and_update_kv_cache = mock.Mock()
    proposer._dummy_draft_forward = mock.Mock()
    proposer.precompile()
    proposer._dummy_precompute_and_update_kv_cache.assert_called_once_with(
        num_tokens=2048, num_reqs=8, num_blocks=4, sync=True
    )
    proposer._dummy_draft_forward.assert_called_once_with(
        num_tokens=40, use_max_model_len=True, sync=True
    )


@pytest.mark.parametrize("has_sampler", [False, True])
def test_model_sampler_prepared_after_parent_weight_sharing(has_sampler):
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    proposer = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    proposer.runner.mesh.size = 1
    model = SimpleNamespace(
        compute_draft_logits=None,
        markov_embed=None,
        markov_bias=None,
        map_draft_to_target=None,
        has_own_lm_head=False,
        has_own_embed_tokens=False,
    )
    sampler = mock.Mock()
    if has_sampler:
        model.prepare_tpu_draft_sampler = mock.Mock(return_value=sampler)
    target = object()

    def share_weights(actual_target):
        assert actual_target is target
        proposer.draft_model = model

    with mock.patch.object(DFlashProposer, "load_model", side_effect=share_weights):
        proposer.load_model(target)
    if has_sampler:
        model.prepare_tpu_draft_sampler.assert_called_once_with(
            tp_size=1, block_size=4, sample_from_anchor=True
        )
        assert proposer._decode_samples is sampler
    else:
        assert proposer._decode_samples is None


@pytest.mark.parametrize("sampler_mode", ["absent", "unsupported", "supported"])
def test_model_sampler_fallback_retains_vocab_remapping_and_hidden(sampler_mode):
    import inspect

    proposer = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    hidden = torch.arange(16, dtype=torch.float32).view(8, 2)
    logits = torch.tensor([[0.0, 1.0, 0.0]]).expand(8, 3)
    proposer.draft_model = SimpleNamespace(
        model=lambda **kwargs: hidden,
        compute_draft_logits=lambda x: logits,
        markov_embed=lambda ids: ids,
        markov_bias=lambda ids: torch.zeros((ids.shape[0], 3)),
        map_draft_to_target=lambda ids: ids + 7,
    )
    expected = torch.full((2, 4), 8, dtype=torch.int64)
    if sampler_mode != "absent":
        if sampler_mode == "supported":
            expected = torch.full((2, 4), 9, dtype=torch.int64)
        proposer._decode_samples = mock.Mock(
            return_value=expected if sampler_mode == "supported" else None
        )
    ids = torch.zeros(8, dtype=torch.int64)
    tokens, actual_hidden = inspect.unwrap(DSparkProposer._dflash_forward_and_sample)(
        proposer, ids, ids, 4
    )
    torch.testing.assert_close(tokens, expected)
    assert actual_hidden is hidden
    if sampler_mode != "absent":
        proposer._decode_samples.assert_called_once()
        args = proposer._decode_samples.call_args.args
        torch.testing.assert_close(args[0], hidden)
        assert args[1] is ids and args[2] == 4


def test_accepts_probabilistic_draft_sample_method():
    p = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS},
        draft_sample_method="probabilistic",
    )
    assert p._probabilistic is True


def test_rejects_probabilistic_with_replicated_drafter_under_tp():
    with pytest.raises(ValueError, match="replicated drafter"):
        _make_proposer(
            {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS},
            target_tp=2,
            draft_tp=1,
            draft_sample_method="probabilistic",
        )
    # Greedy replicated drafter under TP > 1 remains accepted.
    p_greedy = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS},
        target_tp=2,
        draft_tp=1,
        draft_sample_method="greedy",
    )
    assert p_greedy._probabilistic is False
    # Matching sharded TP (draft_tp == target_tp) is allowed.
    p = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS},
        target_tp=2,
        draft_tp=2,
        draft_sample_method="probabilistic",
    )
    assert p._probabilistic is True


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_probabilistic_forward_gumbel_greedy_fallback_and_tail(
    logits_dtype, sample_from_anchor
):
    import inspect

    k = 3
    block_size = k if sample_from_anchor else k + 1
    batch = 4
    vocab = 5
    proposer = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "sample_from_anchor": sample_from_anchor,
            **_LAYER_IDS,
        },
        num_speculative_tokens=k,
        draft_sample_method="probabilistic",
    )
    hidden = torch.zeros((batch * block_size, 2), dtype=logits_dtype)
    base_logits = torch.tensor(
        [
            [[3.0, 1.0, 0.5, 0.0, -1.0]] * block_size,  # greedy T=0.0 -> argmax 0
            [[0.0, 2.0, 0.5, 0.0, -1.0]] * block_size,  # greedy T=1e-6 -> argmax 1
            [[0.5, 0.4, 0.3, 0.2, 0.1]] * block_size,  # probabilistic T=0.7
            [[0.0, 0.0, 0.0, 0.0, 0.0]] * block_size,  # tail u -> 0 and 1 - eps
        ],
        dtype=torch.float32,
    )

    # Markov bias depends on prev token to verify sequential conditioning.
    def markov_bias(prev_ids):
        out = torch.zeros((prev_ids.shape[0], vocab), dtype=torch.float32)
        for r, tok in enumerate(prev_ids.tolist()):
            out[r, int(tok) % vocab] += 0.25
        return out

    proposer.draft_model = SimpleNamespace(
        model=lambda **kwargs: hidden,
        compute_draft_logits=lambda x: base_logits.reshape(-1, vocab),
        markov_embed=lambda ids: ids,
        markov_bias=markov_bias,
        map_draft_to_target=lambda ids: ids,
    )
    temps = torch.tensor([[0.0], [1e-6], [0.7], [1.0]], dtype=logits_dtype)
    draft_u = torch.full((batch, k, vocab), 0.1, dtype=torch.float32)
    # Give token 4 an overwhelming positive Gumbel jump (u -> 1) on every row;
    # greedy rows must ignore it while row 2 must pick token 4.
    draft_u[:3, :, 4] = 1.0 - 1e-6
    # Exercise exact fp32 clamp extremes (0.0 and 1.0) on row 3 without NaN.
    draft_u[3, :, :] = 0.0
    draft_u[3, 0, 2] = 1.0
    draft_u[3, 1, 3] = 1.0
    draft_u[3, 2, 1] = 1.0

    input_ids = torch.zeros((batch * block_size,), dtype=torch.int64)
    input_ids[0::block_size] = torch.tensor([0, 1, 2, 3])
    actual_hidden = inspect.unwrap(DSparkProposer._dspark_backbone_forward)(
        proposer, input_ids, input_ids
    )
    tokens, draft_logits = inspect.unwrap(DSparkProposer._dspark_sample_probabilistic)(
        proposer, actual_hidden, input_ids, block_size, temps, draft_u
    )

    assert actual_hidden is hidden
    assert tokens.shape == (batch, k)
    assert draft_logits.shape == (batch, k, vocab)
    assert draft_logits.dtype == logits_dtype
    assert torch.isfinite(draft_logits).all()
    assert tokens[0].tolist() == [0, 0, 0]
    assert tokens[1].tolist() == [1, 1, 1]
    assert tokens[2].tolist() == [4, 4, 4]
    assert tokens[3].tolist() == [2, 3, 1]
    # Verify pre-temperature logits match base_logits + markov_bias(prev) cast
    # to logits_dtype (not divided by T=0.7).
    expected_row2_step0 = (base_logits[2, 0] + markov_bias(torch.tensor([2]))[0]).to(
        logits_dtype
    )
    torch.testing.assert_close(draft_logits[2, 0], expected_row2_step0)
    expected_row2_step1 = (base_logits[2, 1] + markov_bias(torch.tensor([4]))[0]).to(
        logits_dtype
    )
    torch.testing.assert_close(draft_logits[2, 1], expected_row2_step1)


def test_probabilistic_forward_reduced_vocab_d2t_scatter():
    import inspect

    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": 2, **_LAYER_IDS},
        num_speculative_tokens=2,
        draft_sample_method="probabilistic",
    )
    # Draft ids [0, 1, 2] map to target ids [2, 5, 7] via EAGLE3 offset [2, 4, 5].
    d2t = torch.tensor([2, 4, 5], dtype=torch.int64)
    hidden = torch.zeros((4, 2), dtype=torch.float32)
    draft_space_logits = torch.tensor(
        [
            [0.5, 4.0, 1.0],
            [0.5, 4.0, 1.0],
            [1.0, 2.0, 0.2],
            [1.0, 2.0, 0.2],
        ],
        dtype=torch.float32,
    )
    draft_model = SimpleNamespace(
        model=lambda **kwargs: hidden,
        compute_draft_logits=lambda x: draft_space_logits,
        markov_embed=lambda ids: ids,
        markov_bias=lambda ids: torch.zeros((ids.shape[0], 3)),
        map_draft_to_target=lambda ids: ids + d2t[ids],
        has_own_lm_head=True,
        has_own_embed_tokens=True,
        draft_id_to_target_id=d2t,
    )
    # Exercise load_model's arange + d2t construction directly.
    with mock.patch.object(
        DFlashProposer,
        "load_model",
        side_effect=lambda _target: setattr(proposer, "draft_model", draft_model),
    ):
        proposer.load_model(object())
    assert proposer._d2t_scatter_index is not None
    assert proposer._d2t_scatter_index.tolist() == [2, 5, 7]

    temps = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    # Give unmapped target id 0 the max u=1.0; it is -inf and must not win.
    draft_u = torch.full((2, 2, 8), 0.1, dtype=torch.float32)
    draft_u[:, :, 0] = 1.0
    draft_u[1, :, 7] = 1.0 - 1e-6
    ids = torch.zeros((4,), dtype=torch.int64)
    tokens, draft_logits = inspect.unwrap(DSparkProposer._dspark_sample_probabilistic)(
        proposer, hidden, ids, 2, temps, draft_u
    )

    assert tokens[0].tolist() == [5, 5]
    assert tokens[1].tolist() == [7, 7]
    for unmapped in (0, 1, 3, 4, 6):
        assert torch.isneginf(draft_logits[:, :, unmapped]).all()
    torch.testing.assert_close(
        draft_logits[0, 0, torch.tensor([2, 5, 7])], draft_space_logits[0]
    )


def test_run_draft_chunk_slices_temperatures_and_stages_upload():
    k, vocab = 2, 6
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": k, **_LAYER_IDS},
        num_speculative_tokens=k,
        draft_sample_method="probabilistic",
    )
    gen = torch.Generator(device="cpu").manual_seed(123)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vocab_size=vocab,
        _hidden_states_dtype=torch.float32,
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _get_sampling_generator=lambda: gen,
        input_batch=SimpleNamespace(
            all_greedy=False,
            temperature_cpu_tensor=torch.tensor([0.3, 0.7, 0.9], dtype=torch.float32),
        ),
    )
    proposer.runner = runner

    recorded: list[tuple[torch.Tensor, torch.Tensor]] = []
    backbone_calls: list[int] = []

    def fake_backbone(input_ids, positions):
        backbone_calls.append(int(input_ids.shape[0]))
        return torch.zeros((input_ids.shape[0], 2), dtype=torch.float32)

    def fake_sample(hidden, input_ids, block_size, temperatures, draft_u):
        recorded.append((temperatures.clone(), draft_u.clone()))
        padded_reqs = input_ids.shape[0] // block_size
        return (
            torch.zeros((padded_reqs, k), dtype=torch.int32),
            torch.zeros((padded_reqs, k, vocab), dtype=torch.float32),
        )

    proposer._dspark_backbone_forward = fake_backbone
    proposer._dspark_sample_probabilistic = fake_sample
    chunk0 = SimpleNamespace(start_index=0, num_reqs=1)
    chunk1 = SimpleNamespace(start_index=1, num_reqs=2)
    proposer._begin_propose([chunk0, chunk1])
    padded_ids = torch.zeros((4 * k,), dtype=torch.int32)
    proposer._run_draft_chunk(chunk0, padded_ids, padded_ids, k)
    proposer._run_draft_chunk(chunk1, padded_ids, padded_ids, k)

    assert backbone_calls == [4 * k, 4 * k]
    assert len(recorded) == 2
    # Chunk 0: [T0, 1.0, 1.0, 1.0]; Chunk 1: [T1, T2, 1.0, 1.0].
    torch.testing.assert_close(
        recorded[0][0], torch.tensor([[0.3], [1.0], [1.0], [1.0]])
    )
    torch.testing.assert_close(
        recorded[1][0], torch.tensor([[0.7], [0.9], [1.0], [1.0]])
    )
    assert recorded[0][1].shape == (4, k, vocab)
    assert recorded[1][1].shape == (4, k, vocab)
    assert recorded[0][1].dtype == torch.float32
    # Both temperature uploads were staged via stage_h2d_upload.
    assert len(runner._unfenced_h2d_sources) == 2


def test_probabilistic_ep_dp_lockstep_shares_backbone():
    """Under probabilistic mode, idle (_dummy_draft_forward), greedy-only, and
    probabilistic ranks all execute the same `_dspark_backbone_forward` graph
    so EP-DP MoE collectives stay identical across ranks."""
    k, vocab = 2, 6
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": k, **_LAYER_IDS},
        num_speculative_tokens=k,
        draft_sample_method="probabilistic",
    )
    gen = torch.Generator(device="cpu").manual_seed(7)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vocab_size=vocab,
        _hidden_states_dtype=torch.float32,
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _get_sampling_generator=lambda: gen,
        mesh=None,
        _dp_num_tokens_across_dp=lambda n: None,
        input_batch=SimpleNamespace(
            all_greedy=True,
            temperature_cpu_tensor=torch.tensor([0.7], dtype=torch.float32),
        ),
    )
    proposer.runner = runner

    events: list[str] = []

    def fake_backbone(input_ids, positions):
        events.append("backbone")
        return torch.zeros((input_ids.shape[0], 2), dtype=torch.float32)

    def fake_greedy(hidden, input_ids, block_size):
        events.append("greedy_head")
        return torch.zeros((input_ids.shape[0] // block_size, k), dtype=torch.int64)

    def fake_prob(hidden, input_ids, block_size, temperatures, draft_u):
        events.append("prob_head")
        n = input_ids.shape[0] // block_size
        return (
            torch.zeros((n, k), dtype=torch.int64),
            torch.zeros((n, k, vocab), dtype=torch.float32),
        )

    proposer._dspark_backbone_forward = fake_backbone
    proposer._dspark_sample_greedy = fake_greedy
    proposer._dspark_sample_probabilistic = fake_prob
    proposer._prepare_dummy_draft_forward = lambda n, _use_max: (
        torch.zeros(n, dtype=torch.int32),
        torch.zeros(n, dtype=torch.int32),
        torch.zeros(n // k + 1, dtype=torch.int32),
        {},
    )

    chunk = SimpleNamespace(start_index=0, num_reqs=1)
    ids = torch.zeros((4 * k,), dtype=torch.int32)

    # 1. Idle rank replay (`_dummy_draft_forward` used by `_dp_dummy_forward`).
    with (
        mock.patch("vllm_torchtpu.spec_decode.dspark.set_forward_context"),
        mock.patch("vllm_torchtpu.spec_decode.dspark.set_vllm_model_wrapper_context"),
        mock.patch("vllm_torchtpu.spec_decode.dspark.token_padding.mark_stage_padding"),
        mock.patch("vllm_torchtpu.spec_decode.dspark.synchronize_tensors"),
    ):
        proposer._dummy_draft_forward(4 * k, use_max_model_len=True, sync=False)
    assert events == ["backbone"]

    # 2. Greedy-only busy rank: shared backbone + local greedy head.
    events.clear()
    runner.input_batch.all_greedy = True
    proposer._begin_propose([chunk])
    toks, logits = proposer._run_draft_chunk(chunk, ids, ids, k)
    assert events == ["backbone", "greedy_head"]
    assert logits is None and toks.shape == (4, k)

    # 3. Non-greedy busy rank: shared backbone + local probabilistic head.
    events.clear()
    runner.input_batch.all_greedy = False
    proposer._begin_propose([chunk])
    toks, logits = proposer._run_draft_chunk(chunk, ids, ids, k)
    assert events == ["backbone", "prob_head"]
    assert logits is not None and logits.shape == (4, k, vocab)


def test_probabilistic_propose_cache_packing_surviving_and_handoff(monkeypatch):
    import inspect

    import numpy as np

    from vllm_torchtpu.spec_decode import draft_logits_cache as cache_mod
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer
    from vllm_torchtpu.spec_decode.draft_logits_cache import DraftLogitsCache

    for name in ("_write_draft_logits_chunk", "_gather_draft_logits_rows"):
        monkeypatch.setattr(
            cache_mod,
            name,
            torch.compile(
                inspect.unwrap(getattr(cache_mod, name)),
                backend="eager",
                fullgraph=True,
                dynamic=False,
            ),
        )

    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": 2, **_LAYER_IDS},
        num_speculative_tokens=2,
        draft_sample_method="probabilistic",
    )
    k, vocab, cap = 2, 4, 4
    runner = SimpleNamespace(
        max_num_reqs=cap,
        vocab_size=vocab,
        _hidden_states_dtype=torch.float32,
        device=torch.device("cpu"),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        requests={"r0": object(), "r1": object(), "r2": object(), "r3": object()},
        input_batch=SimpleNamespace(
            all_greedy=False,
            req_ids=["r0", "r1", "r2"],
            temperature_cpu_tensor=torch.tensor([0.7, 0.8, 0.9]),
        ),
    )
    cache = DraftLogitsCache(runner, k)
    runner._draft_logits_cache = cache
    proposer.runner = runner

    # Single-chunk write with discard on index 1 ("r1").
    c0 = SimpleNamespace(start_index=0, num_reqs=3)
    logits0 = torch.arange(cap * k * vocab, dtype=torch.float32).reshape(cap, k, vocab)
    proposer._begin_propose([c0])
    proposer._end_propose([c0], [logits0], discard_req_indices=[1])
    assert cache._table is not None
    table = cache._table
    assert set(cache._slot_map) == {"r0", "r2"}
    assert table.shape == (cap * k + 1, vocab)
    # Immutable zero sink row stays zero; src_rows + write_mask staged via H2D helper.
    assert torch.equal(table[cache.sink_row], torch.zeros(vocab))
    assert len(runner._unfenced_h2d_sources) == 2
    torch.testing.assert_close(
        table[cache._slot_map["r0"] * k : (cache._slot_map["r0"] + 1) * k], logits0[0]
    )
    torch.testing.assert_close(
        table[cache._slot_map["r2"] * k : (cache._slot_map["r2"] + 1) * k], logits0[2]
    )

    # Multi-chunk write for r1 and r3 while r0 is paused and r2 finished.
    # Persistent table is updated in place without reallocation.
    del runner.requests["r2"]
    runner.input_batch.req_ids = ["r1", "r3"]
    c_a = SimpleNamespace(start_index=0, num_reqs=1)
    c_b = SimpleNamespace(start_index=1, num_reqs=1)
    logits_a = torch.full((2, k, vocab), 11.0)
    logits_a[1] = 99.0  # padding row -> never written (masked out), never sink_row
    logits_b = torch.full((2, k, vocab), 22.0)
    logits_b[1] = 88.0
    proposer._begin_propose([c_a, c_b])
    proposer._end_propose([c_a, c_b], [logits_a, logits_b], discard_req_indices=[])
    assert cache._table is table
    assert set(cache._slot_map) == {"r0", "r1", "r3"}
    assert len(set(cache._slot_map.values())) == 3
    assert torch.equal(table[cache.sink_row], torch.zeros(vocab))
    torch.testing.assert_close(
        table[cache._slot_map["r0"] * k : (cache._slot_map["r0"] + 1) * k], logits0[0]
    )
    torch.testing.assert_close(
        table[cache._slot_map["r1"] * k : (cache._slot_map["r1"] + 1) * k], logits_a[0]
    )
    torch.testing.assert_close(
        table[cache._slot_map["r3"] * k : (cache._slot_map["r3"] + 1) * k], logits_b[0]
    )

    # Greedy step on r1 drops r1's entry, preserves paused r0 & r3 in place.
    runner.input_batch.all_greedy = True
    runner.input_batch.req_ids = ["r1"]
    proposer._begin_propose([SimpleNamespace(start_index=0, num_reqs=1)])
    assert proposer._propose_probabilistic is False
    proposer._end_propose([SimpleNamespace(start_index=0, num_reqs=1)], [None], [])
    assert set(cache._slot_map) == {"r0", "r3"}

    # Verify gather_chunk handles reordering, missing ids, zero-length drafts,
    # sink padding, stages both uploads, and consumes entries.
    staged_before = len(runner._unfenced_h2d_sources)
    runner.input_batch.req_ids = ["r3", "r_zero", "r1", "r0"]
    md = SimpleNamespace(
        draft_token_ids=torch.zeros(6, dtype=torch.int32),
        draft_lengths_cpu=np.array([1, 0, 2, 2], dtype=np.int32),
    )
    gathered, has_mask = cache.gather_chunk(md, 0, 4, 6)
    assert len(runner._unfenced_h2d_sources) == staged_before + 2
    assert has_mask.tolist() == [True, False, False, True, True, False]
    torch.testing.assert_close(gathered[0], logits_b[0, 0])
    assert torch.equal(gathered[1], torch.zeros(vocab))
    assert torch.equal(gathered[2], torch.zeros(vocab))
    torch.testing.assert_close(gathered[3:5], logits0[0])
    assert torch.equal(gathered[5], torch.zeros(vocab))
    assert not cache._slot_map

    # Gathering again with empty slot_map returns sink zeros + all-False mask.
    gathered2, has_mask2 = cache.gather_chunk(md, 0, 4, 6)
    assert has_mask2.tolist() == [False] * 6
    assert torch.equal(gathered2, torch.zeros((6, vocab)))

    # drop() invalidates finished/preempted/resumed ids and prune_missing()
    # removes ids no longer in runner.requests.
    cache._slot_map.update({"p1": 0, "p2": 1, "keep": 2, "gone": 3})
    cache.drop({"p1", "p2"})
    assert set(cache._slot_map) == {"keep", "gone"}
    cache.prune_missing({"keep"})
    assert set(cache._slot_map) == {"keep"}

    # prepare_prefill_handoff drops only the handoff chunks' requests and
    # non-live entries while preserving paused live requests.
    runner.requests = {"keep": object(), "handoff": object()}
    runner.input_batch.req_ids = ["handoff"]
    cache._slot_map.update({"keep": 2, "handoff": 1, "stale": 3})
    proposer.draft_chunks = [SimpleNamespace(start_index=0, num_reqs=1)]
    with mock.patch.object(DFlashProposer, "prepare_prefill_handoff"):
        proposer.prepare_prefill_handoff()
    assert cache._slot_map == {"keep": 2}


def test_estimate_spec_decode_hbm_reserve():
    from vllm_torchtpu.utils import MIN_NUM_SEQS, estimate_spec_decode_hbm_reserve

    def _cfg(method, sample_method, max_num_seqs=48, dtype=torch.bfloat16):
        return SimpleNamespace(
            speculative_config=None
            if method is None
            else SimpleNamespace(
                method=method,
                draft_sample_method=sample_method,
                num_speculative_tokens=5,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            model_config=SimpleNamespace(get_vocab_size=lambda: 129280, dtype=dtype),
        )

    assert estimate_spec_decode_hbm_reserve(_cfg(None, "greedy")) == 0
    assert estimate_spec_decode_hbm_reserve(_cfg("dspark", "greedy")) == 0
    assert estimate_spec_decode_hbm_reserve(_cfg("eagle", "probabilistic")) == 0
    expected = (48 * 5 + 1) * 129280 * 2 + (48 * 5) * 129280 * 4
    assert estimate_spec_decode_hbm_reserve(_cfg("dspark", "probabilistic")) == expected
    # max_num_seqs < MIN_NUM_SEQS uses the same floor as TPUModelRunner.max_num_reqs.
    expected_small = (MIN_NUM_SEQS * 5 + 1) * 129280 * 2 + (
        MIN_NUM_SEQS * 5
    ) * 129280 * 4
    assert (
        estimate_spec_decode_hbm_reserve(
            _cfg("dspark", "probabilistic", max_num_seqs=4)
        )
        == expected_small
    )


def test_probabilistic_zero_uniform_maps_to_lower_tail():
    """Exact 0.0 draws from TPU's 2^-23 torch.rand lattice must map to the
    negative lower Gumbel tail, never overriding high-probability tokens."""
    import inspect

    k, vocab = 2, 16
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": k, **_LAYER_IDS},
        num_speculative_tokens=k,
        draft_sample_method="probabilistic",
    )
    base_logits = torch.zeros((k, vocab), dtype=torch.bfloat16)
    base_logits[:, 5] = 30.0
    proposer.draft_model = SimpleNamespace(
        compute_draft_logits=lambda x: base_logits,
        markov_embed=lambda ids: ids,
        markov_bias=lambda ids: torch.zeros(
            (ids.shape[0], vocab), dtype=torch.bfloat16
        ),
    )
    hidden = torch.zeros((k, 4), dtype=torch.bfloat16)
    input_ids = torch.zeros((k,), dtype=torch.int32)
    temps = torch.ones((1, 1), dtype=torch.bfloat16)
    # Token 11 gets u == 0.0 (lower endpoint of torch.rand); token 5 must win.
    draft_u = torch.full((1, k, vocab), 0.5, dtype=torch.float32)
    draft_u[:, :, 11] = 0.0
    tokens, _ = inspect.unwrap(DSparkProposer._dspark_sample_probabilistic)(
        proposer, hidden, input_ids, k, temps, draft_u
    )
    assert tokens.tolist() == [[5, 5]]


def test_probabilistic_precompile_warms_heads_without_rerunning_backbone(monkeypatch):
    """Head precompile warms both heads on dummy hidden states and constant
    draft_u without re-running `_dspark_backbone_forward` or the sampling
    generator, and exercises real `DraftLogitsCache.precompile_write`."""
    import inspect

    from vllm_torchtpu.spec_decode import draft_logits_cache as cache_mod
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer
    from vllm_torchtpu.spec_decode.draft_logits_cache import DraftLogitsCache

    monkeypatch.setattr(
        cache_mod,
        "_write_draft_logits_chunk",
        torch.compile(
            inspect.unwrap(cache_mod._write_draft_logits_chunk),
            backend="eager",
            fullgraph=True,
            dynamic=False,
        ),
    )

    k, vocab, hidden_size, cap = 4, 16, 64, 4
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, "dspark_block_size": k, **_LAYER_IDS},
        num_speculative_tokens=k,
        draft_sample_method="probabilistic",
    )
    proposer.speculative_config.draft_model_config.get_hidden_size = lambda: hidden_size
    proposer.draft_model = object()
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    runner.vocab_size = vocab
    runner.max_num_reqs = cap
    runner._hidden_states_dtype = torch.bfloat16
    cache = DraftLogitsCache(runner, k)
    runner._draft_logits_cache = cache
    proposer.runner = runner
    proposer._draft_token_paddings = lambda: [8, 16]

    backbone = mock.Mock(side_effect=AssertionError("backbone must not re-run"))
    events: list[tuple] = []

    def fake_greedy(hidden, input_ids, block_size):
        assert block_size == k
        events.append(
            (
                "greedy",
                tuple(hidden.shape),
                hidden.dtype,
                tuple(input_ids.shape),
                input_ids.dtype,
            )
        )
        return torch.zeros((hidden.shape[0] // block_size, k), dtype=torch.int64)

    def fake_prob(hidden, input_ids, block_size, temperatures, draft_u):
        assert block_size == k
        assert torch.equal(draft_u, torch.full(draft_u.shape, 0.5, dtype=torch.float32))
        events.append(
            (
                "prob",
                tuple(hidden.shape),
                hidden.dtype,
                tuple(input_ids.shape),
                input_ids.dtype,
                tuple(temperatures.shape),
                temperatures.dtype,
                tuple(draft_u.shape),
                draft_u.dtype,
            )
        )
        n = hidden.shape[0] // block_size
        return (
            torch.zeros((n, k), dtype=torch.int64),
            torch.full((n, k, vocab), 7.0, dtype=torch.bfloat16),
        )

    def record_sync(tensors, *, wait=False):
        events.append(("sync", wait))

    proposer._dspark_backbone_forward = backbone
    proposer._dspark_sample_greedy = fake_greedy
    proposer._dspark_sample_probabilistic = fake_prob

    with (
        mock.patch.object(DFlashProposer, "precompile") as super_precompile,
        mock.patch("vllm_torchtpu.spec_decode.dspark.set_vllm_model_wrapper_context"),
        mock.patch(
            "vllm_torchtpu.spec_decode.dspark.synchronize_tensors",
            side_effect=record_sync,
        ),
        mock.patch(
            "vllm_torchtpu.spec_decode.draft_logits_cache.synchronize_tensors",
            side_effect=lambda t, *, wait=False: events.append(("cache_sync", wait)),
        ),
    ):
        cache._slot_map["stale"] = 0
        proposer.precompile()

    super_precompile.assert_called_once_with()
    backbone.assert_not_called()
    runner._get_sampling_generator.assert_not_called()
    assert events == [
        ("greedy", (8, hidden_size), torch.bfloat16, (8,), torch.int32),
        ("sync", True),
        (
            "prob",
            (8, hidden_size),
            torch.bfloat16,
            (8,),
            torch.int32,
            (2, 1),
            torch.bfloat16,
            (2, k, vocab),
            torch.float32,
        ),
        ("sync", True),
        ("cache_sync", True),
        ("greedy", (16, hidden_size), torch.bfloat16, (16,), torch.int32),
        ("sync", True),
        (
            "prob",
            (16, hidden_size),
            torch.bfloat16,
            (16,),
            torch.int32,
            (4, 1),
            torch.bfloat16,
            (4, k, vocab),
            torch.float32,
        ),
        ("sync", True),
        ("cache_sync", True),
    ]
    assert cache._table is not None
    assert torch.equal(
        cache._table[cache.sink_row], torch.zeros(vocab, dtype=torch.bfloat16)
    )
    assert not cache._slot_map


def test_sample_spec_verify_chunk_gathers_draft_logits_at_nonzero_offset(monkeypatch):
    """`_sample_spec_verify_chunk` aligns `DraftLogitsCache.gather_chunk` with a
    non-zero `cur_start_idx` slice and passes the logits to rejection_sampler."""
    import inspect

    import numpy as np

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    from vllm_torchtpu.spec_decode import draft_logits_cache as cache_mod
    from vllm_torchtpu.spec_decode.draft_logits_cache import DraftLogitsCache

    for name in ("_write_draft_logits_chunk", "_gather_draft_logits_rows"):
        monkeypatch.setattr(
            cache_mod,
            name,
            torch.compile(
                inspect.unwrap(getattr(cache_mod, name)),
                backend="eager",
                fullgraph=True,
                dynamic=False,
            ),
        )

    k, vocab, cap = 2, 5, 4
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vocab_size = vocab
    runner.max_num_reqs = cap
    runner._hidden_states_dtype = torch.float32
    runner._registered_h2d_sources = set()
    runner._unfenced_h2d_sources = []
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    runner.requests = {f"r{i}": object() for i in range(4)}
    runner.input_batch = SimpleNamespace(
        req_ids=["r0", "r1", "r2", "r3"],
        temperature_cpu_tensor=torch.tensor([0.5, 0.6, 0.7, 0.8]),
        top_k_cpu_tensor=torch.zeros(4, dtype=torch.int32),
        top_p_cpu_tensor=torch.ones(4, dtype=torch.float32),
    )

    cache = DraftLogitsCache(runner, k)
    runner._draft_logits_cache = cache
    # Populate slots for r0, r2, r3 (leaving r1 uncached).
    chunk_all = SimpleNamespace(start_index=0, num_reqs=4)
    stored_logits = torch.arange(cap * k * vocab, dtype=torch.float32).reshape(
        cap, k, vocab
    )
    cache.store_chunks([chunk_all], [stored_logits], discard_req_indices=[1])

    # Verify chunk covering cur_start_idx=2..4 (requests r2, r3).
    logits = torch.zeros((6, vocab), dtype=torch.float32)
    md = SimpleNamespace(
        draft_token_ids=torch.tensor([1, 2, 3, 4, 0, 0], dtype=torch.int32),
        draft_lengths=torch.tensor([2, 2], dtype=torch.int32),
        draft_lengths_cpu=np.array([2, 2], dtype=np.int32),
        bonus_logits_indices=torch.tensor([2, 5], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 1, 3, 4, 0, 0], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 1, 1, 0, 0], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 0, 1, 0, 0], dtype=torch.int32),
    )

    captured: dict = {}

    def fake_rejection_sampler(**kwargs):
        captured.update(kwargs)
        return torch.zeros((2, k + 1), dtype=torch.int32)

    fake_rejection_sampler.synthetic_mode = False
    runner.rejection_sampler = fake_rejection_sampler
    runner.spec_gather_bonus_and_target_logits = lambda x, b, t: (
        x[b],
        x[t],
    )
    runner.sample_from_logits_func = lambda x, *a, **kw: torch.zeros(
        (x.shape[0], 1), dtype=torch.int64
    )

    gen = torch.Generator(device="cpu").manual_seed(0)
    runner._sample_spec_verify_chunk(
        logits=logits,
        md=md,
        grammar_output=None,
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
        cur_start_idx=2,
        cur_end_idx=4,
        all_greedy=False,
        sampling_generator=gen,
        min_toks=None,
    )

    assert captured["has_draft_logits"].tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    torch.testing.assert_close(captured["draft_logits"][0:2], stored_logits[2])
    torch.testing.assert_close(captured["draft_logits"][2:4], stored_logits[3])
    assert torch.equal(captured["draft_logits"][4:6], torch.zeros((2, vocab)))
    # r0 (outside cur_start_idx=2..4) must remain cached; r2 and r3 were consumed.
    assert set(cache._slot_map) == {"r0"}
