# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import mock

import numpy as np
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
    hf_dict, num_speculative_tokens=4, dp_rank=0, dp_size=1, **spec_fields
):
    # The vLLM 0.29 drafting fields at their defaults; tests override them.
    fields = dict(
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        dspark_draft_topk=None,
        rejection_sample_method="standard",
    )
    fields.update(spec_fields)
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=1,
        draft_model_config=SimpleNamespace(hf_config=_FakeHFConfig(hf_dict)),
        **fields,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048, seed=0),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn": mock.MagicMock(),
            },
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_rank=dp_rank,
            tensor_parallel_size=1,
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


def test_probabilistic_selects_sampled_drafting():
    hf = {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS}
    greedy = _make_proposer(hf)
    assert not greedy.probabilistic
    assert "_dflash_forward_and_sample" not in vars(greedy)
    p = _make_proposer(hf, draft_sample_method="probabilistic")
    assert p.probabilistic
    # propose() and the precompile/lockstep replays all reach the sampled
    # forward through this attribute.
    assert p._dflash_forward_and_sample == p._probabilistic_forward_and_sample
    assert p._draft_rng_state.shape == (1, 2)
    assert p._draft_rng_state.dtype == torch.int32


def test_probabilistic_draft_keys_differ_across_dp_ranks():
    # Each rank's vocabulary slice must draw its own noise.
    hf = {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS}
    keys = {
        int(
            _make_proposer(
                hf, dp_rank=rank, dp_size=4, draft_sample_method="probabilistic"
            )._draft_rng_state[0, 0]
        )
        for rank in range(4)
    }
    assert len(keys) == 4


def test_probabilistic_needs_the_dense_layout():
    with pytest.raises(ValueError, match="sample_from_anchor"):
        _make_proposer(
            {"mask_token_id": 5, "sample_from_anchor": False, **_LAYER_IDS},
            draft_sample_method="probabilistic",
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


def test_draft_model_adds_smaller_request_buckets():
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS}, num_speculative_tokens=5
    )
    proposer.draft_model = SimpleNamespace(draft_request_paddings=(2, 4))
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[2048],
        num_reqs_paddings=[8, 16],
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=None,
        _dp_step_max_reqs=1,
    )
    assert proposer._draft_token_paddings() == [10, 20, 40, 80]
    assert proposer._dp_draft_bucket() == 10
    proposer.runner._dp_step_max_reqs = 3
    assert proposer._dp_draft_bucket() == 20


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
            tp_size=1, block_size=4, sample_from_anchor=True, probabilistic=False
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


def _probabilistic_proposer_with_fake_draft():
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS},
        draft_sample_method="probabilistic",
    )
    hidden = torch.arange(16, dtype=torch.float32).view(8, 2)
    # Token 1 leads by 1.0; the Markov bias is zero.
    logits = torch.tensor([[0.0, 1.0, 0.0]]).expand(8, 3)
    proposer.draft_model = SimpleNamespace(
        model=lambda **kwargs: hidden,
        compute_draft_logits=lambda x: logits,
        markov_embed=lambda ids: ids,
        markov_bias=lambda ids: torch.zeros((ids.shape[0], 3)),
        map_draft_to_target=lambda ids: ids + 7,
    )
    return proposer, hidden


@pytest.mark.parametrize("sampler_mode", ["absent", "unsupported", "supported"])
def test_probabilistic_forward_uses_the_fused_sampler_or_samples_itself(
    sampler_mode,
):
    import inspect

    proposer, hidden = _probabilistic_proposer_with_fake_draft()
    state = torch.tensor([[11, 3]], dtype=torch.int32)
    fused = torch.full((2, 4), 9, dtype=torch.int64)
    fused_state = torch.tensor([[11, 4]], dtype=torch.int32)
    if sampler_mode != "absent":
        proposer._decode_samples = mock.Mock(
            return_value=(fused, fused_state) if sampler_mode == "supported" else None
        )
    ids = torch.zeros(8, dtype=torch.int64)
    forward = inspect.unwrap(DSparkProposer._sampled_forward_and_sample)
    # T = 0: the greedy draft (token 1, remapped to 8).
    tokens, actual_hidden, next_state, kept = forward(
        proposer, ids, ids, 4, torch.zeros(2), state
    )
    assert actual_hidden is hidden
    if sampler_mode == "supported":
        assert tokens is fused and next_state is fused_state and kept is None
        args = proposer._decode_samples.call_args.args
        assert args[1] is ids and args[2] == 4 and args[4] is state
        return
    torch.testing.assert_close(tokens, torch.full((2, 4), 8, dtype=torch.int64))
    torch.testing.assert_close(next_state, torch.tensor([[11, 4]], dtype=torch.int32))
    # Real acceptance keeps the pre-temperature logits the draws came from.
    torch.testing.assert_close(kept, torch.tensor([0.0, 1.0, 0.0]).expand(2, 4, 3))
    # T = 1: draws from softmax([0, 1, 0]) (p(1) = 0.58), per state.
    drawn = torch.cat(
        [
            forward(
                proposer,
                ids,
                ids,
                4,
                torch.ones(2),
                torch.tensor([[11, step]], dtype=torch.int32),
            )[0].reshape(-1)
            for step in range(200)
        ]
    )
    counts = torch.bincount(drawn - 7, minlength=3).double()
    probs = torch.softmax(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), -1)
    expected = probs * drawn.numel()
    # 99.9th percentile of chi-square with 2 degrees of freedom.
    assert float(((counts - expected) ** 2 / expected).sum()) < 13.8


def test_probabilistic_forward_threads_the_draw_state_through_every_forward():
    proposer, _ = _probabilistic_proposer_with_fake_draft()
    proposer.runner.input_batch.temperature_cpu_tensor = torch.tensor([0.0, 0.7])
    proposer._draft_rng_state = torch.tensor([[5, 1]], dtype=torch.int32)
    calls = []

    def sampled(input_ids, positions, block_size, temperature, state):
        calls.append((temperature.clone(), state.clone()))
        step = torch.tensor([[0, 1]], dtype=torch.int32)
        return "tokens", "hidden", state + step, torch.zeros(3, 4, 3)

    proposer._sampled_forward_and_sample = sampled
    ids = torch.zeros(12, dtype=torch.int64)
    # A dummy forward (no chunk): zero temperatures, and it advances the state
    # (an idle rank's vocabulary slice still draws for the busy ranks' rows).
    assert proposer._dflash_forward_and_sample(ids, ids, 4) == ("tokens", "hidden")
    torch.testing.assert_close(calls[-1][0], torch.zeros(3))
    torch.testing.assert_close(calls[-1][1], torch.tensor([[5, 1]], dtype=torch.int32))
    assert proposer._q_entries == []
    # A real chunk: its requests' temperatures (greedy stays 0), padded; its
    # draft logits are kept.
    proposer._cur_chunk = SimpleNamespace(start_index=0, num_reqs=2)
    proposer._dflash_forward_and_sample(ids, ids, 4)
    torch.testing.assert_close(calls[-1][0], torch.tensor([0.0, 0.7, 0.0]))
    torch.testing.assert_close(calls[-1][1], torch.tensor([[5, 2]], dtype=torch.int32))
    torch.testing.assert_close(
        proposer._draft_rng_state, torch.tensor([[5, 3]], dtype=torch.int32)
    )
    assert [entry[:2] for entry in proposer._q_entries] == [(0, 2)]
    assert proposer._cur_chunk is None


def test_probabilistic_keeps_draft_logits_only_under_real_acceptance():
    hf = {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS}
    assert _make_proposer(hf, draft_sample_method="probabilistic").cache_draft_logits
    assert not _make_proposer(
        hf, draft_sample_method="probabilistic", rejection_sample_method="synthetic"
    ).cache_draft_logits
    assert not _make_proposer(hf).cache_draft_logits


def test_kept_draft_logits_follow_request_ids_and_verified_tokens():
    proposer, _ = _probabilistic_proposer_with_fake_draft()
    proposer.runner.input_batch.req_ids = ["a", "b", "c"]
    vocab = 3
    # Chunk 0 drafted requests a, b (padded to 3 rows); chunk 1 drafted c.
    q0 = torch.arange(3 * 2 * vocab, dtype=torch.float32).view(3, 2, vocab)
    t0 = torch.tensor([[1, 2], [0, 1], [0, 0]])
    q1 = 100 + torch.arange(1 * 2 * vocab, dtype=torch.float32).view(1, 2, vocab)
    t1 = torch.tensor([[2, 2]])
    proposer._q_entries = [(0, 2, q0, t0), (2, 1, q1, t1)]
    proposer._finish_q_cache()
    # The verify batch is reordered: c (2 drafts), a (1 draft), b (2 drafts),
    # padded to 6 slots; b's second verified draft differs from the kept one.
    drafts = torch.tensor([2, 2, 1, 0, 2, -1], dtype=torch.int32)
    rows, valid = proposer.sampled_draft_rows(
        ["c", "a", "b"], np.array([2, 1, 2]), drafts
    )
    torch.testing.assert_close(rows[0], q1[0, 0])
    torch.testing.assert_close(rows[1], q1[0, 1])
    torch.testing.assert_close(rows[2], q0[0, 0])
    torch.testing.assert_close(rows[3], q0[1, 0])
    assert valid.tolist() == [True, True, True, True, False, False]
    # A request the last propose did not draft keeps the delta test.
    rows, valid = proposer.sampled_draft_rows(["d"], np.array([1]), drafts[:1])
    assert valid.tolist() == [False]
