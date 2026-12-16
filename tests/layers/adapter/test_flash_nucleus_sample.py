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
"""FlashNucleus adapter: head admission, logits parity with vLLM's
``LogitsProcessor``, and sampling through the op's jax function."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)

from tests.layers.adapter.flash_nucleus_test_utils import (
    HIDDEN,
    assert_exact_sample,
    exact_inputs,
    install_host_op,
    make_owner,
    to_jax,
)
from vllm_torchtpu.kernels.flash_nucleus import FlashNucleusConfig, Sample
from vllm_torchtpu.kernels.flash_nucleus.common import project_logits
from vllm_torchtpu.layers.adapter.custom_ops import flash_nucleus_op
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.sample import flash_nucleus
from vllm_torchtpu.layers.adapter.sample.flash_nucleus import FlashNucleusHead

VOCAB = 2000  # the head pads it to 2048, so 48 rows are padding
ROWS = 8
BF16 = torch.bfloat16
FP32 = torch.float32


def _owner(dtype: torch.dtype = BF16, **kwargs):
    table, _ = exact_inputs(VOCAB, ROWS, dtype, seed=0)
    return make_owner(table, **kwargs)


@pytest.mark.parametrize(("k_lane", "max_top_k"), [(4, 80), (2, 40), (8, 160)])
def test_max_top_k_is_a_fixed_share_of_the_candidates(k_lane, max_top_k):
    config = FlashNucleusConfig(
        weight_transposed=False, logit_dtype=jnp.bfloat16, k_lane=k_lane
    )

    assert FlashNucleusHead(BF16, config).max_top_k == max_top_k


def test_resolve_head_describes_the_head():
    head = flash_nucleus.resolve_head(_owner(scale=0.75, soft_cap=30.0), BF16)

    assert head == FlashNucleusHead(
        hidden_dtype=BF16,
        config=FlashNucleusConfig(
            weight_transposed=False,
            logit_dtype=jnp.bfloat16,
            scale=0.75,
            soft_cap=30.0,
        ),
    )
    assert head.num_candidates == 512
    assert head.max_top_k == 80
    assert flash_nucleus.rng_width(head) == 512 + 4


def test_resolve_head_reads_the_weight_layout():
    head = flash_nucleus.resolve_head(_owner(transposed=True), BF16)

    assert isinstance(head, FlashNucleusHead)
    assert head.config.weight_transposed


class _QuantizedMethod(QuantizeMethodBase):
    def create_weights(self, layer, *args, **kwargs):
        raise NotImplementedError

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError


def _plain_embedding(owner):
    owner.lm_head = VocabParallelEmbedding(VOCAB, HIDDEN, disable_tp=True)


def _quantized(owner):
    owner.lm_head.quant_method = _QuantizedMethod()


def _fewer_tokens(owner):
    owner.logits_processor.org_vocab_size = VOCAB - 8


def _mislabeled_layout(owner):
    setattr(owner.lm_head, WEIGHT_FLIPPED_ATTR, True)


def _tensor_parallel(owner):
    owner.lm_head.tp_size = 2


@pytest.mark.parametrize(
    ("kwargs", "mutate", "reason"),
    [
        ({}, _plain_embedding, "not a ParallelLMHead"),
        ({}, _quantized, "quantized (_QuantizedMethod)"),
        ({"bias": True}, None, "has a bias"),
        ({}, _tensor_parallel, "tensor-parallel (tp_size 2)"),
        ({}, _fewer_tokens, "keeps 1992 tokens of an lm_head with 2000"),
        ({}, _mislabeled_layout, "does not hold 2048 tokens along dim 1"),
        ({"scale": 0.0}, None, "non-positive logit scale 0.0"),
        ({"soft_cap": 0.0}, None, "non-positive soft_cap 0.0"),
        (
            {"head_dtype": FP32, "transposed": True},
            None,
            "head_dtype torch.float32 with a [hidden, vocab] lm_head weight",
        ),
    ],
)
def test_resolve_head_refuses_with_a_reason(kwargs, mutate, reason):
    owner = _owner(**kwargs)
    if mutate is not None:
        mutate(owner)

    resolved = flash_nucleus.resolve_head(owner, BF16)

    assert isinstance(resolved, str) and reason in resolved, resolved


def test_resolve_head_refuses_a_hidden_size_the_kernel_does_not_support():
    owner = make_owner(torch.zeros((VOCAB, 100), dtype=BF16))

    resolved = flash_nucleus.resolve_head(owner, BF16)

    assert isinstance(resolved, str), resolved
    assert "hidden states of size 100" in resolved


@pytest.mark.parametrize(
    ("hidden_dtype", "weight_dtype", "head_dtype", "logits"),
    [
        (BF16, BF16, None, jnp.bfloat16),
        (BF16, BF16, BF16, jnp.bfloat16),
        (FP32, FP32, None, jnp.float32),
        (FP32, FP32, FP32, jnp.float32),
        # head_dtype casts the hidden states and the weight up to float32.
        (BF16, BF16, FP32, jnp.float32),
        (BF16, FP32, FP32, jnp.float32),
        (BF16, torch.float16, FP32, "unsupported lm_head weight dtype torch.float16"),
        (torch.float16, BF16, FP32, "unsupported hidden-state dtype torch.float16"),
        (FP32, FP32, BF16, "head_dtype torch.bfloat16 with torch.float32 hidden"),
        # Without a cast, vLLM multiplies the operands as they are.
        (FP32, BF16, None, "torch.float32 hidden states with a torch.bfloat16"),
        (FP32, BF16, FP32, "torch.float32 hidden states with a torch.bfloat16"),
        (BF16, FP32, None, "torch.bfloat16 hidden states with a torch.float32"),
        (torch.float16, torch.float16, None, "unsupported logits dtype torch.float16"),
    ],
)
def test_resolve_head_dtypes(hidden_dtype, weight_dtype, head_dtype, logits):
    """``logits`` is the dtype the head's logits have, or why the kernel
    cannot reproduce them."""
    owner = _owner(weight_dtype, head_dtype=head_dtype)

    resolved = flash_nucleus.resolve_head(owner, hidden_dtype)

    if isinstance(logits, str):
        assert isinstance(resolved, str) and logits in resolved, resolved
    else:
        assert isinstance(resolved, FlashNucleusHead), resolved
        assert resolved.config.logit_dtype is logits
        assert resolved.hidden_dtype == hidden_dtype


_ADMITTED_DTYPES = pytest.mark.parametrize(
    ("hidden_dtype", "weight_dtype", "head_dtype"),
    [
        (BF16, BF16, None),
        (FP32, FP32, None),
        (BF16, BF16, FP32),
        (BF16, FP32, FP32),
    ],
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"soft_cap": 32.0},
        {"scale": 0.75},
        {"soft_cap": 4.0, "scale": 1.75},
        {"transposed": True, "soft_cap": 32.0},
    ],
)
def test_kernel_logits_equal_logits_processor(kwargs):
    """The config ``resolve_head`` derives makes the kernel's logits bit-equal
    to vLLM's ``LogitsProcessor`` on the same head.

    The kernel reproduces the processor as compiled for TPU, which folds its
    constants; on the host the two agree for a power-of-two ``soft_cap`` and a
    ``scale`` that bfloat16 holds exactly. The TPU test below covers the rest.
    """
    table, hidden_states = exact_inputs(VOCAB, ROWS, BF16, seed=1)
    owner = make_owner(table, **kwargs)
    head = flash_nucleus.resolve_head(owner, BF16)
    assert isinstance(head, FlashNucleusHead)

    want = owner.logits_processor(owner.lm_head, hidden_states)
    got = project_logits(
        to_jax(hidden_states), to_jax(owner.lm_head.weight.data), head.config
    )

    assert want.dtype == BF16 and want.shape == (ROWS, VOCAB)
    np.testing.assert_array_equal(np.asarray(got)[:, :VOCAB], want.float().numpy())


@_ADMITTED_DTYPES
def test_kernel_logits_equal_logits_processor_in_each_dtype(
    hidden_dtype, weight_dtype, head_dtype
):
    """Without a soft cap: float32 ``tanh`` differs in the last bit between
    torch and XLA on the host. The TPU test below covers it."""
    table, hidden_states = exact_inputs(VOCAB, ROWS, FP32, seed=1)
    hidden_states = hidden_states.to(hidden_dtype)
    owner = make_owner(table.to(weight_dtype), head_dtype=head_dtype, scale=1.75)
    head = flash_nucleus.resolve_head(owner, hidden_dtype)
    assert isinstance(head, FlashNucleusHead)

    want = owner.logits_processor(owner.lm_head, hidden_states)
    got = project_logits(
        to_jax(hidden_states), to_jax(owner.lm_head.weight.data), head.config
    )

    assert want.dtype == (head_dtype or hidden_dtype)
    np.testing.assert_array_equal(np.asarray(got)[:, :VOCAB], want.float().numpy())


@pytest.mark.tpu_test
@_ADMITTED_DTYPES
def test_kernel_logits_equal_compiled_logits_processor_on_tpu(
    hidden_dtype, weight_dtype, head_dtype
):
    """Bit-equal to the ``LogitsProcessor`` graph torch_tpu compiles, for a
    ``soft_cap`` and a ``scale`` that bfloat16 does not hold exactly."""
    from torch_tpu._internal import pallas

    table, hidden_states = exact_inputs(VOCAB, ROWS, FP32, seed=1)
    hidden_states = hidden_states.to(hidden_dtype)
    owner = make_owner(
        table.to(weight_dtype), head_dtype=head_dtype, soft_cap=30.0, scale=0.9
    ).to("tpu")
    head = flash_nucleus.resolve_head(owner, hidden_dtype)
    assert isinstance(head, FlashNucleusHead)

    def kernel_logits(x: jax.Array, weight: jax.Array) -> jax.Array:
        return project_logits(x, weight, head.config)

    dtypes = (hidden_dtype, weight_dtype, head_dtype)
    name = "_".join(str(dtype).rpartition(".")[2] for dtype in dtypes)
    op = pallas.jax_op(f"pallas::test_flash_nucleus_logits_{name}", kernel_logits)
    op.register_fake(
        lambda x, weight: torch.empty(
            (x.shape[0], weight.shape[0]), dtype=torch.float32, device=x.device
        )
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def both(hidden_states):
        want = owner.logits_processor(owner.lm_head, hidden_states)
        return want, op(hidden_states, owner.lm_head.weight)

    want, got = both(hidden_states.to("tpu"))

    assert want.dtype == (head_dtype or hidden_dtype)
    np.testing.assert_array_equal(
        got.cpu().numpy()[:, :VOCAB], want.cpu().float().numpy()
    )


def test_seed_word_packs_two_uniforms_into_32_bits():
    u_high = torch.tensor([0x1234, 0xFFFF, 0x0000]) / 65536
    u_low = torch.tensor([0xABCD, 0xFFFF, 0x0001]) / 65536

    words = flash_nucleus._seed_word(u_high, u_low)

    assert words.dtype == torch.int32
    assert [word & 0xFFFFFFFF for word in words.tolist()] == [
        0x1234ABCD,
        0xFFFFFFFF,
        0x00000001,
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"transposed": True, "soft_cap": 4.0},
        {"head_dtype": FP32},
        {"dtype": FP32, "hidden_dtype": FP32, "scale": 1.75},
    ],
)
def test_sample_is_exact_against_logits_processor(monkeypatch, kwargs):
    """``sample`` on a real head draws from the distribution vLLM's
    ``LogitsProcessor`` defines: greedy ties, top-k, top-p, pure temperature,
    and a top_k wider than the candidates."""
    kwargs = dict(kwargs)
    hidden_dtype = kwargs.pop("hidden_dtype", BF16)
    table, hidden_states = exact_inputs(VOCAB, ROWS, FP32, seed=2)
    # Row 0 is greedy with its two best tokens tied; the lower id must win.
    hidden_states[0] = 1.0
    table[1500] = table[700] = 1.0
    hidden_states = hidden_states.to(hidden_dtype)
    owner = make_owner(table.to(kwargs.pop("dtype", BF16)), **kwargs)
    head = flash_nucleus.resolve_head(owner, hidden_dtype)
    assert isinstance(head, FlashNucleusHead)
    install_host_op(monkeypatch, head)
    temperatures = torch.tensor([0.0, 1.0, 0.5, 0.25, 1.0, 2.0, 0.5, 1.0])
    top_k = torch.tensor([0, 0, 5, 40, VOCAB, 0, 600, 1], dtype=torch.int32)
    top_p = torch.tensor([1.0, 1.0, 1.0, 0.9, 0.5, 0.95, 0.9, 1.0])
    gen = torch.Generator().manual_seed(3)
    u = torch.rand((ROWS, flash_nucleus.rng_width(head)), generator=gen)

    out = flash_nucleus.sample(
        owner,
        head,
        hidden_states,
        temperatures,
        top_k,
        top_p,
        u,
        torch.ones(ROWS, dtype=torch.bool),
    )

    assert out.token_ids.shape == (ROWS, 1) and out.token_ids.dtype == torch.int64
    assert out.logprobs.logprob_token_ids.dtype == torch.int32
    assert torch.equal(out.logprobs.logprob_token_ids, out.token_ids.to(torch.int32))
    assert out.logprobs.logprobs.shape == (ROWS, 1)
    assert out.logprobs.logprobs.dtype == torch.float32
    assert out.logprobs.selected_token_ranks.dtype == torch.int32
    logits = owner.logits_processor(owner.lm_head, hidden_states).float()
    assert logits[0, 700] == logits[0, 1500] == logits[0].max()
    assert_exact_sample(
        logits,
        temperatures,
        top_k,
        top_p,
        out.token_ids[:, 0],
        out.logprobs.logprobs[:, 0],
        out.logprobs.selected_token_ranks,
    )


def test_sample_feeds_the_op_from_the_head_and_the_uniforms(monkeypatch):
    owner = _owner()
    owner.lm_head.org_vocab_start_index.fill_(4096)
    head = flash_nucleus.resolve_head(owner, BF16)
    assert isinstance(head, FlashNucleusHead)
    received = {}

    def op(*tensors):
        received.update(zip(inspect.signature(sample_fn).parameters, tensors))
        return (torch.zeros(ROWS, dtype=torch.int32),) * 3

    sample_fn = flash_nucleus_op._sample_fn(head.config)
    monkeypatch.setitem(flash_nucleus_op._ops, head.config, op)
    u = torch.rand((ROWS, 516), generator=torch.Generator().manual_seed(4))
    need_rank = torch.arange(ROWS) % 2 == 0

    flash_nucleus.sample(
        owner,
        head,
        torch.zeros((ROWS, HIDDEN), dtype=BF16),
        torch.ones(ROWS),
        torch.zeros(ROWS, dtype=torch.int32),
        torch.ones(ROWS),
        u,
        need_rank,
    )

    assert torch.equal(received["u_cand"], u[:, :512])
    assert torch.equal(
        received["seed0"], flash_nucleus._seed_word(u[:, 512], u[:, 513])
    )
    assert torch.equal(
        received["seed1"], flash_nucleus._seed_word(u[:, 514], u[:, 515])
    )
    assert received["need_rank"] is need_rank
    assert received["weight"] is owner.lm_head.weight
    assert received["vocab_start"].tolist() == [4096]
    assert received["num_padding"].tolist() == [48]
    assert received["vocab_start"].dtype == received["num_padding"].dtype == torch.int32


def test_op_passes_its_operands_to_the_kernel(monkeypatch):
    config = FlashNucleusConfig(weight_transposed=False, logit_dtype=jnp.bfloat16)
    operands = {
        name: jnp.full((2,), index, dtype=jnp.int32)
        for index, name in enumerate(
            inspect.signature(flash_nucleus_op._sample_fn(config)).parameters
        )
    }
    calls = []

    def kernel(x, weight, params, u_cand, vocab_start, num_padding, **kwargs):
        calls.append(((x, weight, u_cand, vocab_start, num_padding), params, kwargs))
        return Sample(tokens=1, log_probs=2, ranks=3, certified=4)

    monkeypatch.setattr(flash_nucleus_op, "flash_nucleus_sample", kernel)

    out = flash_nucleus_op._sample_fn(config)(**operands)

    assert out == (1, 2, 3)
    ((positional, params, kwargs),) = calls
    for name, got in zip(
        ("x", "weight", "u_cand", "vocab_start", "num_padding"), positional
    ):
        assert got is operands[name], name
    for name in ("temperatures", "top_k", "top_p", "need_rank"):
        assert getattr(params, name) is operands[name], name
    for name in ("seed0", "seed1"):
        seed = getattr(params, name)
        assert seed.dtype == jnp.uint32
        assert seed.tolist() == operands[name].tolist(), name
    assert kwargs == {"config": config}


def test_sample_rejects_hidden_states_of_another_dtype(monkeypatch):
    owner = _owner()
    head = flash_nucleus.resolve_head(owner, BF16)
    assert isinstance(head, FlashNucleusHead)
    install_host_op(monkeypatch, head)

    with pytest.raises(AssertionError, match="admitted for torch.bfloat16"):
        flash_nucleus.sample(
            owner,
            head,
            torch.zeros((1, HIDDEN), dtype=torch.float32),
            torch.zeros(1),
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1),
            torch.zeros((1, flash_nucleus.rng_width(head))),
            torch.zeros(1, dtype=torch.bool),
        )
