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

import math
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_torchtpu.spec_decode import utils


def test_own_vocab_weights_are_kept_when_tp_layout_matches():
    target_embed = object()
    target_head = object()
    draft_embed = object()
    draft_head = object()
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=target_head,
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed),
        lm_head=draft_head,
        has_own_embed_tokens=True,
        has_own_lm_head=True,
    )

    utils.maybe_share_embeddings(draft, target, tp_layout_matches=True)
    utils.maybe_share_lm_head(
        draft, target, draft_replicated=False, tp_layout_matches=True
    )

    assert draft.model.embed_tokens is draft_embed
    assert draft.lm_head is draft_head


@pytest.mark.parametrize("has_own_embed_tokens", [None, True])
def test_draft_keeps_own_embed_when_target_embed_is_on_another_pp_stage(
    has_own_embed_tokens,
):
    # Only the first PP stage builds a DeepseekV2 target's embed_tokens.
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=PPMissingLayer()))
    draft_embed = object()
    draft = SimpleNamespace(model=SimpleNamespace(embed_tokens=draft_embed))
    if has_own_embed_tokens is not None:
        draft.has_own_embed_tokens = has_own_embed_tokens

    utils.maybe_share_embeddings(draft, target, tp_layout_matches=True)

    assert draft.model.embed_tokens is draft_embed


@pytest.mark.parametrize(
    ("draft_embed", "has_own_embed_tokens", "force_share"),
    [(None, None, False), (object(), None, True), (object(), False, False)],
    ids=["no-draft-embed", "force-share", "declares-no-own-embed"],
)
def test_draft_needing_target_embed_raises_when_it_is_on_another_pp_stage(
    draft_embed, has_own_embed_tokens, force_share
):
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=PPMissingLayer()))
    draft = SimpleNamespace(model=SimpleNamespace(embed_tokens=draft_embed))
    if has_own_embed_tokens is not None:
        draft.has_own_embed_tokens = has_own_embed_tokens

    with pytest.raises(RuntimeError, match="not on this pipeline stage"):
        utils.maybe_share_embeddings(
            draft, target, tp_layout_matches=True, force_share=force_share
        )


@pytest.mark.parametrize("tp_layout_matches", [True, False])
def test_draft_shares_a_gpt_oss_target_embedding(monkeypatch, tp_layout_matches):
    # gpt-oss keeps its input embedding at `model.embedding`.
    target_embed = object()
    target = SimpleNamespace(model=SimpleNamespace(embedding=target_embed))
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None), has_own_embed_tokens=False
    )
    populated = []
    monkeypatch.setattr(
        utils,
        "populate_draft_embed_from_target",
        lambda d, embed: populated.append((d, embed)),
    )

    utils.maybe_share_embeddings(draft, target, tp_layout_matches=tp_layout_matches)

    if tp_layout_matches:
        assert draft.model.embed_tokens is target_embed
        assert populated == []
    else:
        assert populated == [(draft, target_embed)]


def test_draft_sharing_raises_when_the_target_has_no_embedding():
    target = SimpleNamespace(model=SimpleNamespace())
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None), has_own_embed_tokens=False
    )

    with pytest.raises(RuntimeError, match="or target_lm.model.embedding"):
        utils.maybe_share_embeddings(draft, target, tp_layout_matches=True)


def test_handoff_seed_tokens_replaces_only_rows_with_a_published_send():
    from types import SimpleNamespace

    seed = torch.tensor([11, 22, 33], dtype=torch.int32)
    metadata = SimpleNamespace(
        reqs_to_send={
            "a": SimpleNamespace(next_prompt_token_id=7),
            "c": SimpleNamespace(next_prompt_token_id=None),
        }
    )
    runner = SimpleNamespace(
        device=seed.device, _unfenced_h2d_sources=[], _registered_h2d_sources=set()
    )
    out = utils.handoff_seed_tokens(runner, seed, ["a", "b", "c"], metadata)
    assert out.tolist() == [7, 22, 33]
    assert seed.tolist() == [11, 22, 33]
    # No metadata, or no send with a token: the seed is returned as is.
    assert utils.handoff_seed_tokens(runner, seed, ["a"], None) is seed
    assert (
        utils.handoff_seed_tokens(
            runner, seed, ["b"], SimpleNamespace(reqs_to_send={"a": object()})
        )
        is seed
    )


def test_handoff_seed_tokens_reach_device_without_blocking(h2d_copies):
    """A prefill producer seeds on every publishing step: the rows and tokens
    reach the device without blocking, so the host does not wait for the
    device's queued work."""
    copies = h2d_copies("vllm_torchtpu/spec_decode/utils.py")
    test_handoff_seed_tokens_replaces_only_rows_with_a_published_send()
    assert copies.blocking == []
    assert copies.non_blocking == []
    assert copies.staged


class _SharedHeadLayer(torch.nn.Module):
    def __init__(self, hidden: int, vocab: int):
        super().__init__()
        self.shared_head = torch.nn.Module()
        self.shared_head.head = torch.nn.Linear(hidden, vocab, bias=False)


def _make_mtp_draft(num_layers: int = 1, hidden: int = 2, vocab: int = 3):
    """A DeepSeek/GLM-5.2-shaped MTP draft: no top-level lm_head, one head per
    MTP layer at model.layers.<N>.shared_head.head, LogitsProcessor on the
    inner model."""
    layers = torch.nn.ModuleDict(
        {str(78 + i): _SharedHeadLayer(hidden, vocab) for i in range(num_layers)}
    )
    inner = torch.nn.Module()
    inner.layers = layers
    inner.logits_processor = SimpleNamespace(
        _gather_logits=lambda logits: logits.clone()
    )
    draft = torch.nn.Module()
    draft.model = inner
    return draft


def _make_target(hidden: int = 2, vocab: int = 3):
    return SimpleNamespace(lm_head=torch.nn.Linear(hidden, vocab, bias=False))


def test_mtp_shared_head_is_bound_to_target_lm_head():
    """G1: DeepSeekMTP keeps its head at model.layers.<N>.shared_head.head, so
    the plain lm_head attribute walk never reaches it."""
    draft = _make_mtp_draft(num_layers=2)
    target = _make_target()

    utils.maybe_share_lm_head(
        draft, target, draft_replicated=False, tp_layout_matches=True
    )

    heads = [sh.head for sh in utils.iter_mtp_shared_heads(draft)]
    assert len(heads) == 2
    assert all(h is target.lm_head for h in heads)
    # No dead top-level attribute is invented when shared heads were bound.
    assert not hasattr(draft, "lm_head")


def test_mtp_replicated_draft_overrides_inner_logits_processor():
    """G2: DeepSeekMTP's LogitsProcessor lives on the inner model, so the
    top-level getattr used to return None and skip the TP-gather override."""
    draft = _make_mtp_draft()
    target = _make_target()

    utils.maybe_share_lm_head(
        draft, target, draft_replicated=True, tp_layout_matches=True
    )

    logits = torch.randn(2, 3)
    assert draft.model.logits_processor._gather_logits(logits) is logits


def test_replicated_draft_without_logits_processor_raises():
    draft = _make_mtp_draft()
    del draft.model.logits_processor
    target = _make_target()

    with pytest.raises(RuntimeError, match="LogitsProcessor"):
        utils.maybe_share_lm_head(
            draft, target, draft_replicated=True, tp_layout_matches=True
        )


def test_top_level_lm_head_draft_is_unchanged():
    """Regression: eagle3 / Qwen3.5-MTP drafts have a top-level lm_head and no
    shared_head, so the shared-head walk must be a no-op for them."""
    draft = SimpleNamespace(
        model=SimpleNamespace(),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        logits_processor=SimpleNamespace(_gather_logits=lambda logits: logits.clone()),
    )
    target = _make_target()

    utils.maybe_share_lm_head(
        draft, target, draft_replicated=True, tp_layout_matches=True
    )

    assert draft.lm_head is target.lm_head
    assert list(utils.iter_mtp_shared_heads(draft)) == []
    logits = torch.randn(2, 3)
    assert draft.logits_processor._gather_logits(logits) is logits


def test_fit_rows_returns_slices_or_pads_the_leading_dim():
    t = torch.arange(8, dtype=torch.int32).view(4, 2)
    assert utils.fit_rows(t, 4) is t
    assert torch.equal(utils.fit_rows(t, 2), t[:2])
    out = utils.fit_rows(t, 6, value=-1)
    assert out.dtype == torch.int32 and out.shape == (6, 2)
    assert torch.equal(out[:4], t) and out[4:].eq(-1).all()


def test_disable_ep_weight_filter_for_replicated_draft_copies_parallel_config():
    import copy

    target_pc = SimpleNamespace(tensor_parallel_size=8, enable_ep_weight_filter=True)
    target_cfg = SimpleNamespace(parallel_config=target_pc)
    draft_cfg = copy.copy(target_cfg)

    utils.disable_ep_weight_filter_for_replicated_draft(draft_cfg)

    assert draft_cfg.parallel_config is not target_pc
    assert draft_cfg.parallel_config.enable_ep_weight_filter is False
    assert target_cfg.parallel_config.enable_ep_weight_filter is True


def test_sample_draft_tokens_greedy_rows_take_argmax():
    logits = torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 0.0]])
    temperatures = torch.zeros(2)
    # Noise that would pick a different token in each row if it were
    # honored: a u close to 1 makes that entry win.
    uniform = torch.tensor([[0.5, 1e-6, 0.5], [1e-6, 1.0 - 1e-7, 0.5]])
    token_ids, probs = utils.sample_draft_tokens(logits, temperatures, uniform)
    assert token_ids.tolist() == [1, 0]
    assert probs.shape == (2, 3) and probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(-1), torch.ones(2))


def test_sample_draft_tokens_keeps_the_sampled_distribution():
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    temperatures = torch.tensor([[2.0]])
    # Gumbel-max in logit space: argmax(scaled - log(-log u)). A u close to 1
    # gives a large -log(-log u), so that entry wins however small its
    # probability.
    uniform = torch.tensor([[0.3, 1.0 - 1e-7, 0.3, 0.3]])
    token_ids, probs = utils.sample_draft_tokens(logits, temperatures, uniform)
    assert token_ids.tolist() == [1]
    torch.testing.assert_close(probs, torch.softmax(logits / 2.0, dim=-1))


def test_sample_draft_tokens_samples_the_temperature_scaled_logits():
    # Gumbel noise g = -log(-log u) of 3 on token 0 and 0 on token 1. The
    # logits / T = [0, 2] sample token 0 (3 > 2); unscaled logits [0, 4]
    # would sample token 1 (4 > 3).
    logits = torch.tensor([[0.0, 4.0]])
    uniform = torch.tensor([[math.exp(-math.exp(-3.0)), math.exp(-1.0)]])
    token_ids, probs = utils.sample_draft_tokens(logits, torch.tensor([[2.0]]), uniform)
    assert token_ids.tolist() == [0]
    torch.testing.assert_close(probs, torch.softmax(logits / 2.0, dim=-1))


def test_sample_draft_tokens_mixed_rows_and_temperature_shape():
    logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [1.0, 1.0]])
    temperatures = torch.tensor([0.0, 1.0, 0.5])  # 1-D form
    # A u close to 1 makes that entry win when the noise is honored, so each
    # row's noise disagrees with its argmax.
    uniform = torch.full((3, 2), 0.5)
    uniform[0, 1] = 1.0 - 1e-7  # greedy row 0 ignores it
    uniform[1, 0] = 1.0 - 1e-7  # row 1 samples token 0 against its logits
    uniform[2, 1] = 1.0 - 1e-7  # row 2 samples token 1; argmax ties go to 0
    token_ids, probs = utils.sample_draft_tokens(logits, temperatures, uniform)
    assert token_ids.tolist() == [0, 0, 1]
    # Greedy rows are scaled by 1 (not 0): finite, normalized probabilities.
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs[2], torch.tensor([0.5, 0.5]))


def test_disable_routed_experts_for_draft_leaves_the_target_on():
    import copy

    from vllm.config import AuxOutputConfig

    target_aux = AuxOutputConfig(enable_return_routed_experts=True, max_bytes=4096)
    target_cfg = SimpleNamespace(aux_output_config=target_aux)
    draft_cfg = copy.copy(target_cfg)

    utils.disable_routed_experts_for_draft(draft_cfg)

    assert not draft_cfg.aux_output_config.enabled
    assert draft_cfg.aux_output_config.max_bytes == 4096
    assert target_cfg.aux_output_config is target_aux
    assert target_aux.enabled
