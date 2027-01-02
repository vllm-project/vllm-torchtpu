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
"""Host tests of Hy4-Flash's DFly draft model: its blocks' math, the fused
slot and residual order of its forward, the sequential drafts and the
weight loading."""

from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from tests.models.hy_v4_flash.settings_test_utils import install_settings
from vllm_torchtpu.models.hy_v4_flash import dfly

D, WIDTH = 16, 24
CONFIG = SimpleNamespace(hidden_size=D, rms_norm_eps=1e-6)


def _rms(x, weight):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight


def _fill(module, gen):
    for param in module.parameters():
        param.data.copy_(torch.randn(param.shape, generator=gen))


def test_fusion_mixes_the_target_hidden_into_the_bonus_embedding(
    tensor_parallel_group, vllm_config_context
):
    gen = torch.Generator().manual_seed(0)
    fusion = dfly.DFlyFusion(CONFIG, "mtp_fusion").float()
    _fill(fusion, gen)
    anchors, hidden = torch.randn(3, D, generator=gen), torch.randn(3, D, generator=gen)

    got = fusion(anchors, hidden)

    mixed = torch.cat(
        (_rms(anchors, fusion.enorm.weight), _rms(hidden, fusion.hnorm.weight)), -1
    )
    want = anchors + fusion.gate * (mixed @ fusion.eh_proj.weight.T)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_hidden_correction_adds_a_swiglu_of_both_normalized_inputs(
    tensor_parallel_group, vllm_config_context
):
    gen = torch.Generator().manual_seed(1)
    correction = dfly.DFlyHiddenCorrection(CONFIG, WIDTH, "hidden_correction").float()
    _fill(correction, gen)
    hidden, embed = torch.randn(3, D, generator=gen), torch.randn(3, D, generator=gen)

    got = correction(hidden, embed)

    mixed = torch.cat(
        (
            _rms(hidden, correction.hidden_norm.weight),
            _rms(embed, correction.embed_norm.weight),
        ),
        -1,
    )
    gate, up = (mixed @ correction.gate_up_proj.weight.T).split(WIDTH, -1)
    want = (
        hidden + (torch.nn.functional.silu(gate) * up) @ correction.down_proj.weight.T
    )
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_forward_fuses_slot_zero_and_runs_the_plain_residual():
    """Each block's slot 0 takes the fusion of its embedding and the target's
    hidden state at that row; the other slots keep their embeddings; each
    layer gets its own words and the previous layer's residual; the final
    norm adds the residual."""
    calls = []

    def layer(i):
        def run(positions, hidden, residual, words):
            calls.append((i, hidden.clone(), residual, words))
            return hidden * 2, hidden if residual is None else residual + hidden

        return run

    fake = SimpleNamespace(
        block_size=3,
        tree_pages=None,
        mtp_fusion=lambda anchors, target: anchors + 100 * target,
        layers=[layer(0), layer(1)],
        norm=lambda hidden, residual: (hidden + residual, None),
    )
    embeds = torch.arange(8.0).unsqueeze(1)  # 2 blocks of 3, then 2 padding rows
    # Per token: each block's rows carry its request's state, padding zeros.
    target = torch.tensor([1.0, 1, 1, 2, 2, 2, 0, 0]).unsqueeze(1)
    words = torch.arange(2 * 8).view(2, 8, 1, 1)

    got = dfly.HYV4FlashDFlyModel.forward(fake, embeds, torch.arange(8), target, words)

    fused = torch.tensor([100.0, 1, 2, 203, 4, 5, 6, 7]).unsqueeze(1)
    (i0, h0, r0, w0), (i1, h1, r1, w1) = calls
    assert (i0, i1) == (0, 1) and r0 is None
    assert torch.equal(h0, fused) and torch.equal(w0, words[0])
    assert torch.equal(h1, 2 * fused) and torch.equal(r1, fused)
    assert torch.equal(w1, words[1])
    torch.testing.assert_close(got, 4 * fused + 3 * fused)


def test_drafts_chain_each_token_into_the_next_correction():
    """Draft k reads slot k + 1 and the embedding of the token before it: the
    bonus, then draft k - 1."""
    vocab = 10
    seen = []

    def correction(hidden, embed):
        seen.append(embed.clone())
        return hidden + embed

    model = SimpleNamespace(block_size=4, hidden_correction=correction)
    fake = SimpleNamespace(
        model=model,
        # Token t embeds to one-hot(t + 1): each draft is the previous + 1
        # unless the slot's hidden state outweighs it.
        embed_input_ids=lambda ids: torch.nn.functional.one_hot(
            (ids + 1) % vocab, vocab
        ).float(),
        top_tokens=lambda hidden: hidden.argmax(-1),
    )
    hidden = torch.zeros(2 * 4 + 1, vocab)  # 2 requests, then a padding row
    hidden[5, 7] = 5.0  # request 1's slot 1 points at token 7

    got = dfly.HYV4FlashDFlyForCausalLM.draft_tokens(fake, hidden, torch.tensor([2, 0]))

    assert got.tolist() == [[3, 4, 5], [7, 8, 9]]
    assert [e.argmax(-1).tolist() for e in seen] == [[3, 1], [4, 8], [5, 9]]


def test_the_branch_starts_where_the_runner_up_likeliest_takes_over():
    """The branch starts on the chain's runner-up at the depth with the
    largest chain reach times runner-up chance, then reads its own previous
    draft in the chain's passes."""
    vocab = 12

    def top2(hidden):
        p, t = hidden.softmax(-1).topk(2, dim=-1)
        return t[:, 0], p[:, 0], t[:, 1], p[:, 1]

    def embed(ids):
        # Token t embeds to 3 * one-hot(t + 1): greedy drafts count up.
        return 3.0 * torch.nn.functional.one_hot((ids + 1) % vocab, vocab).float()

    model = SimpleNamespace(
        block_size=4, hidden_correction=lambda hidden, e: hidden + e
    )
    fake = SimpleNamespace(
        model=model, embed_input_ids=embed, top2_tokens_and_probs=top2
    )
    hidden = torch.zeros(2 * 4, vocab)
    # Request 0's slots 1-3 hold runner-ups 8, 9 and 10.
    hidden[1, 8], hidden[2, 9], hidden[3, 10] = 1.0, 2.5, 2.0

    drafts, probs, branch, branch_probs, best = (
        dfly.HYV4FlashDFlyForCausalLM.draft_best_branch(
            fake, hidden, torch.tensor([2, 5])
        )
    )

    assert drafts.tolist() == [[3, 4, 5], [6, 7, 8]]
    chain = [(hidden[k] + embed(torch.tensor(k + 1))).softmax(-1) for k in (1, 2, 3)]
    runner_up = [chain[0][8], chain[1][9], chain[2][10]]
    reach = [1.0, chain[0][3], chain[0][3] * chain[1][4]]
    take = [r * q for r, q in zip(reach, runner_up)]
    want = max(range(3), key=lambda j: take[j])
    assert want == 1 and int(best[0]) == want
    # The branch starts on 9 at depth 2 and counts up from it.
    assert branch[0].tolist() == [0, 9, 10]
    torch.testing.assert_close(branch_probs[0, 1], runner_up[1])
    after = (hidden[3] + embed(torch.tensor(9))).softmax(-1)[10]
    torch.testing.assert_close(branch_probs[0, 2], after)
    assert float(branch_probs[0, 0]) == 0.0
    torch.testing.assert_close(probs[0, 0], chain[0][3])


def test_top_tokens_are_the_argmax_of_the_logits():
    """Drafts take the vocab-parallel argmax (`get_top_tokens`): the logits'
    argmax, the first index on a tie, without gathering the logits."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    vocab, hidden_size = 50, 8
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(vocab, hidden_size, generator=generator)
    # Tokens 3 and 7 tie, far above the rest along the first axis.
    weight[3] = weight[7] = 100 * torch.eye(hidden_size)[0]
    lm_head = SimpleNamespace(
        tp_size=1,
        weight=weight,
        quant_method=SimpleNamespace(apply=lambda layer, x, bias=None: x @ weight.T),
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0),
    )
    with set_current_vllm_config(VllmConfig()):
        processor = LogitsProcessor(vocab)
    target = SimpleNamespace(
        logits_processor=processor,
        lm_head=lm_head,
        compute_logits=lambda hidden: processor(lm_head, hidden),
    )
    draft = SimpleNamespace(_target=target, _int8_head=None)
    hidden = torch.randn(6, hidden_size, generator=generator)
    hidden[0] = torch.eye(hidden_size)[0]

    got = dfly.HYV4FlashDFlyForCausalLM.top_tokens(draft, hidden)
    want = dfly.HYV4FlashDFlyForCausalLM.compute_logits(draft, hidden).argmax(-1)

    assert torch.equal(got, want)
    assert got[0] == 3


def _int8_draft(vocab, org_vocab, weight, *, device):
    """A draft whose target's lm_head holds `weight`, quantized to int8."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(vocab, weight.shape[1], params_dtype=torch.bfloat16)
    head.weight.data = weight
    with set_current_vllm_config(VllmConfig()):
        processor = LogitsProcessor(org_vocab)
    target = SimpleNamespace(logits_processor=processor, lm_head=head.to(device))
    draft = torch.nn.Module()
    draft._target = target
    dfly.HYV4FlashDFlyForCausalLM._quantize_head(draft, target)
    return draft


def test_int8_head_refuses_a_soft_capped_head(tensor_parallel_group):
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(64, 16, params_dtype=torch.bfloat16)
    target = SimpleNamespace(
        logits_processor=SimpleNamespace(soft_cap=30.0, scale=1.0), lm_head=head
    )

    with pytest.raises(NotImplementedError, match="debug.dfly_int8_head to false"):
        dfly.HYV4FlashDFlyForCausalLM._quantize_head(torch.nn.Module(), target)


@pytest.mark.tpu_test
def test_int8_head_drafts_the_argmax_of_the_logits(tensor_parallel_group):
    """With `Settings.dfly_int8_head`, drafts are the bf16 logits' argmax
    wherever it leads by more than the int8 error, the first index on a tie,
    and never a row past the vocabulary."""
    vocab, org_vocab, k = 4224, 4200, 512  # 4224: a partial last block
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(vocab, k, generator=gen) * k**-0.5
    hidden = torch.randn(16, k, generator=gen)
    # Row 4210 is past the vocabulary: it must lose though it scores best.
    weight[4210] = hidden[0] / 4
    # Rows 5 and 3000 tie far above the rest for hidden 1.
    weight[5] = weight[3000] = hidden[1] / 4
    weight, hidden = weight.bfloat16(), hidden.bfloat16()
    draft = _int8_draft(vocab, org_vocab, weight, device="tpu")

    got = dfly.HYV4FlashDFlyForCausalLM.top_tokens(draft, hidden.to("tpu")).cpu()

    logits = hidden.double() @ weight.double().T
    logits[:, org_vocab:] = -torch.inf
    top2 = logits.topk(2).values
    clear = top2[:, 0] - top2[:, 1] > 1e-2 * top2[:, 0].abs()
    assert got.dtype == torch.int64 and got.shape == (16,)
    assert got[1] == 5 and bool((got < org_vocab).all())
    assert torch.equal(got[clear], logits.argmax(-1)[clear])


@pytest.mark.tpu_test
def test_int8_head_gives_the_runner_up_and_both_probabilities(tensor_parallel_group):
    """`top2_tokens_and_probs`: the bf16 logits' two best tokens wherever they
    lead by more than the int8 error, with their softmax probabilities."""
    vocab, org_vocab, k = 4224, 4200, 512
    gen = torch.Generator().manual_seed(1)
    weight = torch.randn(vocab, k, generator=gen) * 4 * k**-0.5
    hidden = torch.randn(16, k, generator=gen)
    weight, hidden = weight.bfloat16(), hidden.bfloat16()
    draft = _int8_draft(vocab, org_vocab, weight, device="tpu")

    tokens, probs, tokens2, probs2 = (
        x.cpu()
        for x in dfly.HYV4FlashDFlyForCausalLM.top2_tokens_and_probs(
            draft, hidden.to("tpu")
        )
    )

    logits = hidden.double() @ weight.double().T
    logits[:, org_vocab:] = -torch.inf
    top = logits.topk(3)
    gap = 1e-2 * top.values[:, 0].abs()
    clear = (top.values[:, 0] - top.values[:, 1] > gap) & (
        top.values[:, 1] - top.values[:, 2] > gap
    )
    assert bool(clear.sum() > 8)
    assert torch.equal(tokens[clear], top.indices[clear, 0])
    assert torch.equal(tokens2[clear], top.indices[clear, 1])
    assert bool((tokens2 != tokens).all())
    softmax = logits.softmax(-1)
    torch.testing.assert_close(
        probs.double(), softmax.gather(1, tokens[:, None])[:, 0], rtol=0.06, atol=2e-3
    )
    torch.testing.assert_close(
        probs2.double(), softmax.gather(1, tokens2[:, None])[:, 0], rtol=0.06, atol=2e-3
    )


class _Loader:
    is_unused_checkpoint_weight = staticmethod(
        dfly.HYV4FlashDFlyForCausalLM.is_unused_checkpoint_weight
    )

    def __init__(self):
        self.widths = []

    def _build_mlps(self, width):
        self.widths.append(width)

    def _block(self):
        return (2, 2)


def test_maps_the_checkpoint_names_and_reads_the_ffn_width(monkeypatch):
    install_settings(monkeypatch)
    loader = _Loader()
    tensor = torch.zeros(3, 5)
    names = [
        "model.dfly_layers.0.self_attn.q_a_proj.weight",
        "model.dfly_layers.1.mlp.down_proj.weight",
        "model.dfly_layers.1.mlp.gate_proj.weight",
        "model.dfly_layers.final_norm.weight",
        "model.dfly_layers.mtp_fusion.gate",
        "model.dfly_layers.hidden_correction.up_proj.weight",
        "model.dfly_layers.confidence_head.proj.weight",
        "model.layers.41.self_attn.o_proj.weight",
        "lm_head.weight",
    ]

    got = [
        name
        for name, _ in dfly.HYV4FlashDFlyForCausalLM._draft_weights(
            loader, ((name, tensor) for name in names)
        )
    ]

    assert got == [
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.layers.1.mlp.gate_proj.weight",
        "model.norm.weight",
        "model.mtp_fusion.gate",
        "model.hidden_correction.up_proj.weight",
    ]
    # down_proj is [hidden, width], gate_proj [width, hidden].
    assert loader.widths == [5, 3]


def test_the_weights_file_replaces_the_checkpoint_tensors_of_its_names(
    tmp_path, monkeypatch
):
    path = tmp_path / "dfly.safetensors"
    new = torch.full((3, 5), 2.0)
    name = "model.dfly_layers.hidden_correction.up_proj.weight"
    safetensors.torch.save_file({name: new}, str(path))
    install_settings(monkeypatch, dfly_weights=str(path))
    names = [name, "model.dfly_layers.hidden_correction.down_proj.weight"]

    got = dict(
        dfly.HYV4FlashDFlyForCausalLM._draft_weights(
            _Loader(), ((n, torch.zeros(3, 5)) for n in names)
        )
    )

    assert torch.equal(got["model.hidden_correction.up_proj.weight"], new)
    assert not got["model.hidden_correction.down_proj.weight"].any()
    with pytest.raises(ValueError, match="doesn't load"):
        list(
            dfly.HYV4FlashDFlyForCausalLM._draft_weights(
                _Loader(), ((n, torch.zeros(3, 5)) for n in names[1:])
            )
        )
    with pytest.raises(ValueError, match="checkpoint's"):
        list(
            dfly.HYV4FlashDFlyForCausalLM._draft_weights(
                _Loader(), iter([(name, torch.zeros(5, 3))])
            )
        )


def test_dequantizes_each_fp8_weight_with_its_block_scales():
    weight = torch.tensor([[1.0, 2, 3], [4, 5, 6]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[2.0, 0.5]]).bfloat16()
    norm = torch.ones(3).bfloat16()
    weights = [("a.weight_scale_inv", scale), ("b.weight", norm), ("a.weight", weight)]

    got = dict(dfly.HYV4FlashDFlyForCausalLM._dequantized(_Loader(), weights))

    assert list(got) == ["b.weight", "a.weight"] and got["b.weight"] is norm
    want = torch.tensor([[2.0, 4, 1.5], [8, 10, 3]]).bfloat16()
    assert torch.equal(got["a.weight"], want)
    with pytest.raises(ValueError, match="without scales"):
        list(dfly.HYV4FlashDFlyForCausalLM._dequantized(_Loader(), weights[2:]))
