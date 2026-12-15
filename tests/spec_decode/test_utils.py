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


def test_handoff_seed_tokens_replaces_only_rows_with_a_published_send():
    from types import SimpleNamespace

    seed = torch.tensor([11, 22, 33], dtype=torch.int32)
    metadata = SimpleNamespace(
        reqs_to_send={
            "a": SimpleNamespace(next_prompt_token_id=7),
            "c": SimpleNamespace(next_prompt_token_id=None),
        }
    )
    out = utils.handoff_seed_tokens(seed, ["a", "b", "c"], metadata)
    assert out.tolist() == [7, 22, 33]
    assert seed.tolist() == [11, 22, 33]
    # No metadata, or no send with a token: the seed is returned as is.
    assert utils.handoff_seed_tokens(seed, ["a"], None) is seed
    assert (
        utils.handoff_seed_tokens(
            seed, ["b"], SimpleNamespace(reqs_to_send={"a": object()})
        )
        is seed
    )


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


@pytest.mark.parametrize(
    ("tp", "rows", "lead3"), [(16, 16, False), (8, 5, False), (4, 6, True)]
)
def test_column_parallel_eh_proj_matches_replicated(monkeypatch, tp, rows, lead3):
    """Every rank's gathered output equals the replicated nn.Linear, for 2-D
    and 3-D inputs. Small-integer f32 values make every dot product exact in
    any summation order, so equality tests the column split and the gather
    layout."""
    import vllm.distributed as vd

    hidden = 8 * tp
    g = torch.Generator().manual_seed(tp * 7 + rows)
    full = torch.nn.Linear(2 * hidden, hidden, bias=False)
    with torch.no_grad():
        full.weight.copy_(
            torch.randint(-4, 5, (hidden, 2 * hidden), generator=g).float()
        )
    shape = (2, rows, 2 * hidden) if lead3 else (rows, 2 * hidden)
    x = torch.randint(-4, 5, shape, generator=g).float()
    expected = full(x).detach()
    mods = [utils.ColumnParallelEhProj(full.weight, r, tp) for r in range(tp)]

    # The ranks run one after another here, so the fake all-gather works in two
    # passes. Pass 1 records the tensor each rank's forward passes in. Pass 2
    # returns the dim-0 concatenation of those tensors, as the real all-gather
    # does. A forward that gathers the wrong tensor or along another dim fails.
    sent: dict[int, torch.Tensor] = {}
    rank = 0

    def record(t, dim=0):
        assert dim == 0
        sent[rank] = t.clone()
        return t.new_zeros((tp * t.shape[0], *t.shape[1:]))

    def gather(t, dim=0):
        assert dim == 0
        assert torch.equal(t, sent[rank])
        return torch.cat([sent[r] for r in range(tp)], 0)

    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", record)
    for rank, m in enumerate(mods):
        m(x)
    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", gather)
    for rank, m in enumerate(mods):
        out = m(x)
        assert out.shape == expected.shape
        assert torch.equal(out, expected), rank


def test_shard_draft_eh_proj_swaps_only_plain_linear():
    draft = _make_mtp_draft(num_layers=2)
    layers = list(draft.model.layers.values())
    layers[0].eh_proj = torch.nn.Linear(32, 16, bias=False)
    layers[1].eh_proj = torch.nn.Linear(32, 16, bias=True)
    w0 = layers[0].eh_proj.weight.detach().clone()
    assert utils.shard_draft_eh_proj(draft, tp_rank=2, tp_size=4) == 1
    assert isinstance(layers[0].eh_proj, utils.ColumnParallelEhProj)
    assert torch.equal(layers[0].eh_proj.weight, w0[8:12])
    assert type(layers[1].eh_proj) is torch.nn.Linear
    # tp 1, or an output width that tp does not divide: untouched.
    d2 = _make_mtp_draft(num_layers=1)
    next(iter(d2.model.layers.values())).eh_proj = torch.nn.Linear(10, 6, bias=False)
    assert utils.shard_draft_eh_proj(d2, 0, 1) == 0
    assert utils.shard_draft_eh_proj(d2, 0, 4) == 0
