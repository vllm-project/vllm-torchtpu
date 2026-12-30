# SPDX-License-Identifier: Apache-2.0
import inspect
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import TEMPERATURE_EPS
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


def _make_proposer(hf_dict, num_speculative_tokens=4, **spec_fields):
    # The vLLM 0.29 drafting fields at their defaults; tests override them.
    fields = dict(
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        dspark_draft_topk=None,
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
            data_parallel_size=1,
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


def test_probabilistic_selects_sampled_draft():
    # The upstream field (InferenceX's config) is the switch; greedy stays default.
    hf = {"dspark_noise_token_id": 7, "dspark_block_size": 4, **_LAYER_IDS}
    assert not _make_proposer(hf).sampled_draft
    assert _make_proposer(hf, draft_sample_method="probabilistic").sampled_draft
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
        num_tokens=40, rows=40, use_max_model_len=True, sync=True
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


@pytest.mark.parametrize(
    ("method", "enabled", "slots"),
    [
        ("dspark", "0", 4),
        ("dspark", "1", 0),
        ("dflash", "1", 5),
    ],
)
def test_dspark_slots_outside_budget(monkeypatch, method, enabled, slots):
    """VLLM_TPU_DSPARK_SLOTS_OUTSIDE_BUDGET stops charging DSpark's K - 1
    drafting slots to the scheduler budget; other methods keep upstream's."""
    from vllm.config.speculative import SpeculativeConfig

    from vllm_torchtpu.spec_decode import draft_slots

    monkeypatch.setattr(
        SpeculativeConfig,
        "max_num_new_slots_for_drafting",
        SpeculativeConfig.max_num_new_slots_for_drafting,
    )
    monkeypatch.setenv("VLLM_TPU_DSPARK_SLOTS_OUTSIDE_BUDGET", enabled)
    draft_slots.install_if_enabled()
    config = object.__new__(SpeculativeConfig)
    object.__setattr__(config, "method", method)
    object.__setattr__(config, "num_speculative_tokens", 5)
    object.__setattr__(config, "parallel_drafting", True)
    object.__setattr__(config, "draft_model_config", None)
    assert config.max_num_new_slots_for_drafting == slots


@pytest.mark.parametrize("padded_reqs", [2, 4])
def test_fused_verify_cache_holds_the_drawn_logprobs(monkeypatch, padded_reqs):
    """With the fused verify on, each draft is drawn from its cached (bf16)
    q row and the drafter emits that row's log q(x) at the request's
    temperature, in a cache shaped as the verify's warmup compiles it.
    Request 0 is greedy over two logits that tie only once rounded to bf16:
    its draft is the bf16 row's argmax (the first), not the f32 one's."""
    monkeypatch.setenv("VLLM_TPU_DSPARK_FUSED_VERIFY", "1")
    proposer = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS},
        draft_sample_method="probabilistic",
    )
    num_reqs, block, vocab = 2, 4, 16
    runner = proposer.runner
    runner.vocab_size = vocab
    runner.num_reqs_paddings = [2, 4]
    runner.num_reqs_max_model_len = 4
    runner.num_reqs_most_model_len = None
    runner.input_batch.req_ids = ["a", "b"]
    runner.input_batch.temperature_cpu_tensor = torch.tensor([0.0, 1.3])
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn((num_reqs * block, vocab), generator=gen) * 3
    logits[:block] = -10.0
    logits[:block, :2] = torch.tensor([5.0, 5.001])
    # Each hidden row carries its row index, so the head's logits follow
    # whatever row order the drafter feeds it.
    rows = torch.arange(num_reqs * block, dtype=torch.float32).unsqueeze(1)
    model = mock.Mock(return_value=rows.expand(-1, 2))
    model.markov_head.markov_w2.weight = torch.zeros((vocab, 1))
    proposer.draft_model = SimpleNamespace(
        model=model,
        compute_draft_logits=lambda hidden: logits[hidden[:, 0].long()],
        markov_embed=lambda ids: ids,
        markov_bias=lambda ids: torch.zeros((ids.shape[0], vocab)),
        map_draft_to_target=lambda ids: ids,
    )
    proposer._sampled_forward_compiled = MethodType(
        inspect.unwrap(DSparkProposer._sampled_forward_compiled), proposer
    )
    proposer._cur_chunk = SimpleNamespace(start_index=0, num_reqs=num_reqs)
    # With padding requests the forward runs only the live requests' rows.
    ids = torch.zeros(padded_reqs * block, dtype=torch.int64)
    tokens, _ = proposer._run_draft(ids, ids, num_reqs * block)
    assert model.call_args.kwargs["input_ids"].shape == (num_reqs * block,)
    tokens = tokens[:num_reqs]
    proposer._finish_q_cache()

    drafts = proposer.sampled_drafts(
        ["a", "b"],
        np.array([block, block]),
        tokens.reshape(-1).to(torch.int32),
    )
    temps = drafts.temperatures.unsqueeze(1) + TEMPERATURE_EPS
    q = torch.log_softmax(drafts.logits.float() / temps, dim=-1)
    torch.testing.assert_close(
        drafts.logprobs, q.gather(1, drafts.token_ids.long().unsqueeze(1)).squeeze(1)
    )
    assert torch.equal(
        drafts.token_ids[drafts.rows.long()], tokens.reshape(-1).to(torch.int32)
    )
    assert tokens[0].tolist() == [0] * block

    def signature(d):
        return tuple((t.dtype, tuple(t.shape)) for t in d)

    warmed = {signature(d) for d in proposer.dummy_sampled_drafts(num_reqs * block)}
    assert signature(drafts) in warmed
