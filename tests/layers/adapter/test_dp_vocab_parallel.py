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
"""TPU_DP_VOCAB_PARALLEL: the embedding and lm_head sharded over every DP x TP
rank match the unsharded embedding and projection.

Every rank of a DP x TP layout runs in its own thread on CPU, with fake groups
whose collectives exchange real tensors, through vLLM's own
VocabParallelEmbedding / ParallelLMHead / LogitsProcessor (as the
TpuLogitsProcessor the TPU plugin builds it as)."""

import os
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

from vllm_torchtpu import _patch_vllm_vocab_parallel_embedding
from vllm_torchtpu.additional_config_flags import DP_VOCAB_EMBED_ROWS_KEY
from vllm_torchtpu.layers.adapter import dp_vocab_parallel

VOCAB = 250  # pads to 256 = 8 shards of 32 at DP 4 x TP 2
HIDDEN = 16
EMBED_ROWS_ON = {DP_VOCAB_EMBED_ROWS_KEY: True}


class _Exchange:
    """One rendezvous per collective call among a group's members."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.slots: dict[tuple[int, int], torch.Tensor] = {}

    def exchange(self, call: int, rank: int, tensor: torch.Tensor):
        self.slots[(call, rank)] = tensor
        self.barrier.wait()
        parts = [self.slots[(call, r)] for r in range(self.world)]
        self.barrier.wait()
        return parts


class _FakeGroup:
    """The GroupCoordinator surface the module uses, for one rank."""

    def __init__(self, exchange: _Exchange, rank_in_group: int):
        self.exchange = exchange
        self.world_size = exchange.world
        self.rank_in_group = rank_in_group
        self.device_group = self
        self.calls = 0

    def _parts(self, tensor: torch.Tensor):
        self.calls += 1
        return self.exchange.exchange(self.calls, self.rank_in_group, tensor)

    def all_gather(self, tensor, dim=0):
        return torch.cat(self._parts(tensor), dim=dim)

    def reduce_scatter(self, tensor, dim=0):
        total = torch.stack(self._parts(tensor)).sum(0)
        return total.chunk(self.world_size, dim=dim)[self.rank_in_group]

    def all_reduce(self, tensor):
        return torch.stack(self._parts(tensor)).sum(0)

    def all_to_all(self, tensor):
        parts = self._parts(tensor)
        return torch.stack([p[self.rank_in_group] for p in parts])


def _layout(dp: int, tp: int):
    """Per global rank (dp_rank * tp + tp_rank): its EP, DP and TP groups."""
    ep_x = _Exchange(dp * tp)
    dp_x = [_Exchange(dp) for _ in range(tp)]
    tp_x = [_Exchange(tp) for _ in range(dp)]
    return [
        SimpleNamespace(
            ep=_FakeGroup(ep_x, d * tp + t),
            dp=_FakeGroup(dp_x[t], d),
            tp=_FakeGroup(tp_x[d], t),
            dp_rank=d,
        )
        for d in range(dp)
        for t in range(tp)
    ]


def _run_ranks(ranks, fn):
    """fn(rank) on every rank at once; the results in rank order."""
    local = threading.local()
    results: list = [None] * len(ranks)
    errors: list = []

    def run(i):
        local.rank = ranks[i]
        try:
            results[i] = fn(ranks[i])
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            for r in ranks:  # release the peers
                for g in (r.ep, r.dp, r.tp):
                    g.exchange.barrier.abort()

    with (
        patch.object(
            dp_vocab_parallel, "_groups", lambda: (local.rank.dp, local.rank.tp)
        ),
        patch.object(dp_vocab_parallel, "all_to_all", lambda x, g: g.all_to_all(x)),
    ):
        threads = [threading.Thread(target=run, args=(i,)) for i in range(len(ranks))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return results


@pytest.fixture(autouse=True)
def _patched():
    _patch_vllm_vocab_parallel_embedding()
    # A CPU device: the CPU unit-test agents have no TPU device to resolve.
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _build(cls, ranks, table):
    """Stock layers over the `table`'s rows, built through the TPU vocab patch,
    one per rank, each handed its rank's EP group."""
    layers = []
    for r in ranks:
        with (
            patch.dict(os.environ, {"TPU_DP_VOCAB_PARALLEL": "1"}),
            patch.object(dp_vocab_parallel, "group_for_new_layer", return_value=r.ep),
        ):
            layer = cls(table.shape[0], HIDDEN, params_dtype=torch.float32)
        assert getattr(layer, dp_vocab_parallel.DP_VOCAB_ATTR, False)
        layer.weight_loader(layer.weight, table)
        layers.append(layer)
    return layers


@pytest.mark.parametrize("dp, tp", [(4, 2), (2, 1), (1, 4)])
def test_embedding_matches_unsharded(dp, tp):
    torch.manual_seed(0)
    table = torch.randn(VOCAB, HIDDEN)
    ranks = _layout(dp, tp)
    layers = _build(VocabParallelEmbedding, ranks, table)
    assert {layer.weight.shape[0] for layer in layers} == {256 // (dp * tp)}
    # Each engine its own ids (shared by its TP ranks), the same count on all.
    ids = [torch.randint(0, VOCAB, (7,)) for _ in range(dp)]

    # Through the layer's own forward: the TPU vocab patch dispatches it.
    out = _run_ranks(ranks, lambda r: layers[ranks.index(r)](ids[r.dp_rank]))

    for r, got in zip(ranks, out, strict=True):
        torch.testing.assert_close(got, table[ids[r.dp_rank]], rtol=0, atol=0)


@pytest.mark.parametrize("rows", [3, 8])
@pytest.mark.parametrize("dp, tp", [(4, 2), (2, 1)])
def test_lm_head_logits_match_unsharded(dp, tp, rows):
    torch.manual_seed(1)
    table = torch.randn(VOCAB, HIDDEN)
    ranks = _layout(dp, tp)
    heads = _build(ParallelLMHead, ranks, table)
    processor = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)
    # Each engine its own rows (shared by its TP ranks), the same count on all.
    hidden = [torch.randn(rows, HIDDEN) for _ in range(dp)]

    out = _run_ranks(
        ranks, lambda r: processor(heads[ranks.index(r)], hidden[r.dp_rank])
    )

    for r, got in zip(ranks, out, strict=True):
        assert got.shape == (rows, VOCAB)
        torch.testing.assert_close(
            got, hidden[r.dp_rank] @ table.T, rtol=1e-5, atol=1e-5
        )


def test_lm_head_projects_each_engines_rows_once_per_tp_index():
    """An engine's TP ranks hold the same rows, so each rank projects the rows
    of the DP x 1 ranks sharing its TP index, not of all DP x TP ranks."""
    dp, tp, rows = 4, 2, 3
    ranks = _layout(dp, tp)
    heads = _build(ParallelLMHead, ranks, torch.randn(VOCAB, HIDDEN))
    processor = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)
    projected: list[int] = []
    apply_head = processor._apply_head

    def counting_apply_head(lm_head, hidden_states, embedding_bias):
        projected.append(hidden_states.shape[0])
        return apply_head(lm_head, hidden_states, embedding_bias)

    processor._apply_head = counting_apply_head
    hidden = [torch.randn(rows, HIDDEN) for _ in range(dp)]

    _run_ranks(ranks, lambda r: processor(heads[ranks.index(r)], hidden[r.dp_rank]))

    assert projected == [dp * rows] * (dp * tp)


class _OwnLogitsProcessor(LogitsProcessor):
    """A model's LogitsProcessor subclass, which vLLM's out-of-tree
    replacement of LogitsProcessor does not reach."""


def _over_dp(cls):
    (layer,) = _build(cls, _layout(4, 2)[:1], torch.randn(VOCAB, HIDDEN))
    return layer


def _over_tp():
    return VocabParallelEmbedding(
        VOCAB, HIDDEN, params_dtype=torch.float32, disable_tp=True
    )


class _OtherEmbeddingMethod:
    """A quantized table's method: not UnquantizedEmbeddingMethod, which the
    owned-row lookup needs; looks up the stored rows as they are."""

    def embedding(self, layer, ids):
        return torch.nn.functional.embedding(ids, layer.weight)


def _quantized(layer):
    layer.quant_method = _OtherEmbeddingMethod()
    return layer


def _fp8_layout(head):
    # The TPU FP8 method stores an lm_head weight as [hidden, vocab shard].
    head.weight = torch.nn.Parameter(torch.zeros(HIDDEN, 256 // 8))
    return head


def _tied(dp_side):
    dp_layer, tp_layer = _over_dp(ParallelLMHead), _over_tp()
    if dp_side == "lm_head":
        dp_layer.weight = tp_layer.weight
    else:
        tp_layer.weight = dp_layer.weight
    return [tp_layer, dp_layer]


_TPU = dp_vocab_parallel.TpuLogitsProcessor


@pytest.mark.parametrize(
    "build, expected",
    [
        pytest.param(lambda: [_over_tp()], False, id="nothing_over_dp"),
        pytest.param(
            lambda: [_over_dp(ParallelLMHead), _TPU(VOCAB)], True, id="lm_head_over_dp"
        ),
        pytest.param(
            lambda: [_fp8_layout(_over_dp(ParallelLMHead)), _TPU(VOCAB)],
            True,
            id="fp8_lm_head_layout",
        ),
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding)],
            True,
            id="embedding_over_dp_no_processor",
        ),
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding), _TPU(VOCAB)],
            True,
            id="embedding_over_dp",
        ),
        pytest.param(
            lambda: _tied("lm_head"), "shares a weight", id="tied_lm_head_over_dp"
        ),
        pytest.param(
            lambda: _tied("embedding"), "shares a weight", id="tied_embedding_over_dp"
        ),
        pytest.param(
            lambda: [_over_dp(ParallelLMHead)],
            "no LogitsProcessor",
            id="lm_head_over_dp_no_processor",
        ),
        pytest.param(
            lambda: [_over_dp(ParallelLMHead), LogitsProcessor(VOCAB)],
            r"\(LogitsProcessor\)",
            id="stock_processor",
        ),
        pytest.param(
            lambda: [_over_dp(ParallelLMHead), _TPU(VOCAB), _OwnLogitsProcessor(VOCAB)],
            "_OwnLogits",
            id="processor_subclass",
        ),
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding), LogitsProcessor(VOCAB)],
            "a layer is sharded",
            id="embedding_over_dp_stock_processor",
        ),
    ],
)
def test_check_layers_sharded_over_dp(build, expected):
    """Whether the model has a layer over DP, or why it cannot run one: tied
    layers that took different shardings would use the other layer's rows, and
    a stock LogitsProcessor or a subclass would gather DP-split logits over TP
    only (a model may pass its embedding to it as the lm_head). The check keys
    on shared parameters, not weight shapes, so a transposed FP8 lm_head
    passes."""
    model = torch.nn.ModuleList(build())
    if isinstance(expected, str):
        with pytest.raises(NotImplementedError, match=expected):
            dp_vocab_parallel.check_layers_sharded_over_dp(model)
    else:
        assert dp_vocab_parallel.check_layers_sharded_over_dp(model) is expected


def test_register_logits_processor_only_with_the_flag(monkeypatch):
    """Models build LogitsProcessor; under the flag they get TpuLogitsProcessor
    through vLLM's out-of-tree PluggableLayer registry."""
    from vllm.model_executor import custom_op

    monkeypatch.setattr(custom_op, "op_registry_oot", {})
    monkeypatch.setattr(
        dp_vocab_parallel.TpuLogitsProcessor,
        "name",
        dp_vocab_parallel.TpuLogitsProcessor.name,
    )
    monkeypatch.delenv("TPU_DP_VOCAB_PARALLEL", raising=False)
    dp_vocab_parallel.register_logits_processor()
    assert type(LogitsProcessor(VOCAB)) is LogitsProcessor

    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    dp_vocab_parallel.register_logits_processor()
    dp_vocab_parallel.register_logits_processor()  # once per process stage
    assert type(LogitsProcessor(VOCAB)) is dp_vocab_parallel.TpuLogitsProcessor


def test_tp_only_lm_head_keeps_the_stock_path():
    """An lm_head without the flag goes through vLLM's own _get_logits."""
    head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float32, disable_tp=True)
    head.weight.data.copy_(
        torch.nn.functional.pad(torch.randn(VOCAB, HIDDEN), (0, 0, 0, 6))
    )
    hidden = torch.randn(3, HIDDEN)
    got = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)(head, hidden)
    torch.testing.assert_close(got, hidden @ head.weight[:VOCAB].T)


def _config(
    dp=4,
    ep=True,
    pp=1,
    pcp=1,
    dcp=1,
    spec=None,
    lora=None,
    runner="generate",
    mm=False,
    tp=2,
    tied=False,
    mm_inputs=None,
):
    pc = SimpleNamespace(
        data_parallel_size=dp,
        enable_expert_parallel=ep,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        tensor_parallel_size=tp,
    )
    return SimpleNamespace(
        parallel_config=pc,
        speculative_config=spec,
        lora_config=lora,
        model_config=SimpleNamespace(
            runner_type=runner,
            get_vocab_size=lambda: VOCAB,
            is_multimodal_model=mm,
            supports_multimodal_inputs=mm if mm_inputs is None else mm_inputs,
            hf_text_config=SimpleNamespace(tie_word_embeddings=tied),
        ),
    )


def _spec(method="mtp", draft_tp=None):
    return SimpleNamespace(method=method, draft_tensor_parallel_size=draft_tp)


def _group_for(
    monkeypatch,
    config=None,
    vocab=(VOCAB, None, 64),
    dp_size=4,
    ep_rank=None,
    env=(),
    lm_head=False,
):
    """group_for_new_layer for a table of `vocab` (an lm_head when `lm_head`)
    under `config` (default: an eligible DP x TP 2 layout), at DP rank 1, TP
    rank 0, with the flag and `env` set, and the EP rank dp-major unless
    given."""
    tp_size, dp_rank, tp_rank = 2, 1, 0
    for name in ("TPU_GREEDY_TOP_TOKENS", "TORCH_TPU_DP_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    for name, value in env:
        monkeypatch.setenv(name, value)
    if ep_rank is None:
        ep_rank = dp_rank * tp_size + tp_rank
    ep = SimpleNamespace(world_size=dp_size * tp_size, rank_in_group=ep_rank)
    dp = SimpleNamespace(world_size=dp_size, rank_in_group=dp_rank)
    tp = SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank)
    with (
        patch(
            "vllm.config.get_current_vllm_config",
            return_value=config or _config(dp=dp_size),
        ),
        patch("vllm.distributed.parallel_state.get_ep_group", return_value=ep),
        patch("vllm.distributed.parallel_state.get_dp_group", return_value=dp),
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp),
    ):
        return ep, dp_vocab_parallel.group_for_new_layer(*vocab, lm_head=lm_head)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        pytest.param({}, "ep", id="eligible"),
        pytest.param({"lm_head": True}, "ep", id="eligible_lm_head"),
        pytest.param({"env": [("TPU_DP_VOCAB_PARALLEL", "0")]}, None, id="flag_off"),
        pytest.param({"config": _config(dp=1)}, None, id="no_dp"),
        pytest.param({"config": _config(ep=False)}, None, id="no_ep"),
        pytest.param({"config": _config(pp=2)}, None, id="pipeline_parallelism"),
        pytest.param({"config": _config(pcp=2)}, None, id="prefill_context_parallel"),
        pytest.param({"config": _config(dcp=2)}, None, id="decode_context_parallel"),
        # Under speculative decoding the embedding only, with an EAGLE or MTP
        # draft sharded over the TP group, whose forwards every engine runs.
        pytest.param({"config": _config(spec=_spec())}, "ep", id="spec_mtp"),
        pytest.param({"config": _config(spec=_spec("eagle"))}, "ep", id="spec_eagle"),
        pytest.param(
            {"config": _config(spec=_spec("eagle3", draft_tp=2))},
            "ep",
            id="spec_eagle3_sharded_draft",
        ),
        pytest.param(
            {"config": _config(spec=_spec()), "lm_head": True},
            None,
            id="spec_mtp_lm_head",
        ),
        pytest.param(
            {"config": _config(spec=_spec(draft_tp=1))}, None, id="spec_replicated"
        ),
        pytest.param({"config": _config(spec=_spec(), tp=1)}, None, id="spec_tp1"),
        pytest.param({"config": _config(spec=_spec("ngram"))}, None, id="spec_ngram"),
        pytest.param(
            {"config": _config(spec=_spec(), tied=True)}, None, id="spec_tied"
        ),
        pytest.param({"config": _config(lora=object())}, None, id="lora"),
        pytest.param({"config": _config(runner="pooling")}, None, id="pooling_model"),
        pytest.param({"config": _config(mm=True)}, None, id="multimodal_model"),
        # --language-model-only: the engine embeds the ids in the forward.
        pytest.param(
            {"config": _config(spec=_spec(), mm=True, mm_inputs=False)},
            "ep",
            id="spec_mtp_multimodal_language_model_only",
        ),
        pytest.param(
            {"env": [("TPU_GREEDY_TOP_TOKENS", "1")]}, None, id="greedy_top_tokens"
        ),
        # 250 rows pad to 256 (padding_size 64): 8 ranks split it, 6 do not.
        pytest.param({"dp_size": 3}, None, id="vocab_does_not_split_over_dp_x_tp"),
        # Position, per-layer or multimodal tables may run outside the forward.
        pytest.param({"vocab": (128, None, 64)}, None, id="not_the_text_vocab"),
        pytest.param({"ep_rank": 1}, RuntimeError, id="ep_rank_not_dp_major"),
    ],
)
def test_group_for_new_layer(monkeypatch, kwargs, expected):
    """The EP group only for a table over the text vocabulary on an eligible DP
    + EP layout whose padded vocab splits over DP x TP (the embedding only
    under speculative decoding); else None (vLLM's TP sharding), or an error
    for an EP group laid out other than ep_rank = dp_rank * tp_size +
    tp_rank."""
    if expected is RuntimeError:
        with pytest.raises(RuntimeError, match="dp_rank \\* tp_size"):
            _group_for(monkeypatch, **kwargs)
        return
    ep, group = _group_for(monkeypatch, **kwargs)
    assert group is (ep if expected == "ep" else None)


def test_patched_init_marks_layers_built_over_the_dp_group(monkeypatch):
    """The TPU vocab patch hands the stock embedding and lm_head, built without
    a group of their own, the EP group. It leaves alone layers that bring a
    group, disable TP, skip the reduction, or are subclasses that may run their
    own forward."""

    class _OwnForward(VocabParallelEmbedding):
        def forward(self, input_):
            return input_

    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    vpe = "vllm.model_executor.layers.vocab_parallel_embedding"
    ranks = _layout(2, 1)
    with (
        patch.object(
            dp_vocab_parallel, "group_for_new_layer", return_value=ranks[0].ep
        ) as group_for,
        # Layers left on the TP group look it up; a 1-rank one here.
        patch(f"{vpe}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{vpe}.get_tensor_model_parallel_world_size", return_value=1),
    ):
        # params_dtype, org_num_embeddings and padding_size by position.
        flagged = VocabParallelEmbedding(VOCAB, HIDDEN, torch.float32, None, 32)
        head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float32)
        untouched = [
            VocabParallelEmbedding(
                VOCAB, HIDDEN, params_dtype=torch.float32, parallel_group=ranks[0].tp
            ),
            VocabParallelEmbedding(
                VOCAB, HIDDEN, params_dtype=torch.float32, disable_tp=True
            ),
            VocabParallelEmbedding(
                VOCAB, HIDDEN, params_dtype=torch.float32, reduce_results=False
            ),
            _OwnForward(VOCAB, HIDDEN, params_dtype=torch.float32),
        ]
    for layer in (flagged, head):
        assert getattr(layer, dp_vocab_parallel.DP_VOCAB_ATTR, False)
        assert layer.parallel_group is ranks[0].ep
    assert flagged.weight.shape[0] == 128
    # The vocab arguments reach the split check, positional ones included, and
    # whether the layer is an lm_head.
    assert group_for.call_args_list[0].args == (VOCAB, None, 32)
    assert group_for.call_args_list[1].args == (VOCAB, None, 64)
    assert group_for.call_args_list[0].kwargs == {"lm_head": False}
    assert group_for.call_args_list[1].kwargs == {"lm_head": True}
    assert group_for.call_count == 2
    for layer in untouched:
        assert not getattr(layer, dp_vocab_parallel.DP_VOCAB_ATTR, False)


def test_patched_init_skips_the_dp_check_with_the_flag_off(monkeypatch):
    """With the flag off, building a stock embedding takes vLLM's path as is."""
    monkeypatch.delenv("TPU_DP_VOCAB_PARALLEL", raising=False)
    vpe = "vllm.model_executor.layers.vocab_parallel_embedding"
    with (
        patch.object(dp_vocab_parallel, "group_for_new_layer") as group_for,
        patch(f"{vpe}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{vpe}.get_tensor_model_parallel_world_size", return_value=1),
    ):
        layer = VocabParallelEmbedding(VOCAB, HIDDEN, params_dtype=torch.float32)
    group_for.assert_not_called()
    assert not getattr(layer, dp_vocab_parallel.DP_VOCAB_ATTR, False)


def test_shards_lm_head_only_without_speculative_decoding():
    """The runner pads logits batches for an lm_head over DP only where one can
    be built."""
    assert dp_vocab_parallel.shards_lm_head(_config())
    assert not dp_vocab_parallel.shards_lm_head(_config(spec=_spec()))


def test_embed_rows_op_gets_the_rank_local_operands(monkeypatch):
    """With the owned-row op built, an unquantized embedding over the text
    vocabulary hands it this engine's ids, this rank's table and its first row
    as [1, 1, ...] operands; only such tables take it."""
    (layer,) = _build(
        VocabParallelEmbedding, _layout(4, 2)[3:4], torch.randn(VOCAB, HIDDEN)
    )
    calls = []

    def rows(ids, dtype):
        """Distinct per id and column, so a wrong reshape or row order shows."""
        return ids[..., None].to(dtype) * HIDDEN + torch.arange(HIDDEN, dtype=dtype)

    def op(ids, table, start):
        calls.append((ids, table, start))
        return rows(ids, table.dtype)

    monkeypatch.setattr(dp_vocab_parallel, "_EMBED_ROWS", (op, VOCAB))
    ids = torch.randint(0, VOCAB, (2, 3))
    out = dp_vocab_parallel.embedding_forward(layer, ids)

    assert torch.equal(out, rows(ids, torch.float32))
    ((got_ids, table, start),) = calls
    assert got_ids.dtype == torch.int32 and torch.equal(got_ids, ids.reshape(1, 1, 6))
    assert table.shape == (1, 1, 32, HIDDEN)
    assert torch.equal(table[0, 0], layer.weight)
    assert start.dtype == torch.int32 and start.tolist() == [[[3 * 32]]]

    reason = dp_vocab_parallel._embed_rows_skip_reason
    assert reason(layer, VOCAB) is None
    assert dp_vocab_parallel._takes_embed_rows(layer, VOCAB)
    other_vocab = f"{VOCAB} rows, not the {VOCAB + 1}-row text vocabulary"
    assert reason(layer, VOCAB + 1) == other_vocab
    assert not dp_vocab_parallel._takes_embed_rows(layer, VOCAB + 1)
    layer.num_added_embeddings = 1
    assert reason(layer, VOCAB) == "1 added rows"
    assert not dp_vocab_parallel._takes_embed_rows(layer, VOCAB)
    layer.num_added_embeddings = 0
    _quantized(layer)
    assert reason(layer, VOCAB) == "quant_method _OtherEmbeddingMethod"
    assert not dp_vocab_parallel._takes_embed_rows(layer, VOCAB)


def test_embed_rows_op_gets_padded_starts_on_a_tail_shard(monkeypatch):
    """200 rows pad to 256 (padding_size 64), 32 per rank at DP 4 x TP 2, so
    rank 7 holds only padding rows and vLLM clamps its org_vocab_start_index
    to 200. The op still gets rank * 32 as every rank's first row: it derives
    the rank, and so the DP position and TP column whose rows the ragged
    exchange sends and receives, as start // rows."""
    vocab, dp, tp = 200, 4, 2
    ranks = _layout(dp, tp)
    layers = _build(VocabParallelEmbedding, ranks, torch.randn(vocab, HIDDEN))
    rows = 256 // (dp * tp)
    assert {layer.weight.shape[0] for layer in layers} == {rows}
    assert int(layers[-1].org_vocab_start_index) == vocab
    starts = []

    def op(ids, table, start):
        starts.append(int(start))
        return table.new_zeros((*ids.shape, table.shape[-1]))

    monkeypatch.setattr(dp_vocab_parallel, "_EMBED_ROWS", (op, vocab))
    for layer in layers:
        # The op serves no collective here, so the ranks run one at a time.
        dp_vocab_parallel.embedding_forward(layer, torch.tensor([0, vocab - 1]))

    assert starts == [r * rows for r in range(dp * tp)]


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("table_kind", ["quantized", "added_vocab", "other_vocab"])
def test_embedding_forward_keeps_the_lookup_for_tables_the_op_skips(
    monkeypatch, table_kind, compiled
):
    """With the owned-row op built, a table it does not take skips the op and
    gets the reduce-scatter lookup's rows, also in one graph under
    torch.compile(fullgraph=True)."""
    torch.manual_seed(0)
    table = torch.randn(VOCAB, HIDDEN)
    (rank,) = _layout(1, 1)
    (layer,) = _build(VocabParallelEmbedding, [rank], table)
    vocab = VOCAB
    if table_kind == "quantized":
        _quantized(layer)
    elif table_kind == "added_vocab":
        layer.num_added_embeddings = 1
    else:
        vocab = VOCAB + 1
    calls = []

    def op(ids, table, start):
        calls.append(ids)
        return table.new_zeros((*ids.shape, table.shape[-1]))

    monkeypatch.setattr(dp_vocab_parallel, "_EMBED_ROWS", (op, vocab))
    monkeypatch.setattr(dp_vocab_parallel, "_groups", lambda: (rank.dp, rank.tp))
    forward = dp_vocab_parallel.embedding_forward
    if compiled:
        torch._dynamo.reset()
        forward = torch.compile(forward, backend="eager", fullgraph=True)
    ids = torch.randint(0, VOCAB, (2, 3))

    out = forward(layer, ids)

    assert calls == []
    torch.testing.assert_close(out, table[ids], rtol=0, atol=0)


@pytest.mark.parametrize(
    "build, additional_config, orders, built",
    [
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding)],
            EMBED_ROWS_ON,
            (),
            True,
            id="built",
        ),
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding)],
            {DP_VOCAB_EMBED_ROWS_KEY: False},
            (),
            False,
            id="key_off",
        ),
        # TPU_DP_VOCAB_PARALLEL alone keeps its reduce-scatter lookup.
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding)], {}, (), False, id="key_unset"
        ),
        pytest.param(
            lambda: [_over_tp()], EMBED_ROWS_ON, (), False, id="no_layer_over_dp"
        ),
        pytest.param(
            lambda: [_quantized(_over_dp(VocabParallelEmbedding))],
            EMBED_ROWS_ON,
            (),
            False,
            id="only_a_table_it_skips",
        ),
        pytest.param(
            lambda: [
                _quantized(_over_dp(VocabParallelEmbedding)),
                _over_dp(VocabParallelEmbedding),
            ],
            EMBED_ROWS_ON,
            (),
            True,
            id="one_table_it_takes",
        ),
        pytest.param(
            lambda: [_over_dp(ParallelLMHead)],
            EMBED_ROWS_ON,
            (),
            False,
            id="lm_head_only",
        ),
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding)],
            EMBED_ROWS_ON,
            ((0, 1, 2, 3, 4, 5, 6, 7),),
            False,
            id="ep_mesh_in_device_id_order",
        ),
        pytest.param(
            lambda: [_over_dp(VocabParallelEmbedding)],
            EMBED_ROWS_ON,
            ((0, 1, 4, 5, 6, 7, 2, 3),),
            True,
            id="ep_mesh_in_rank_order",
        ),
    ],
)
def test_prebuild_embed_rows(monkeypatch, build, additional_config, orders, built):
    """The owned-row op is built, for buckets of up to `max_tokens`
    ids, with the key on and an embedding over DP that it takes, unless an EP
    mesh orders the devices other than by rank: every JAX op of one compiled
    program shares one device order."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh, mesh_utils

    model = torch.nn.ModuleList(build())
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    config = SimpleNamespace(additional_config=additional_config)
    monkeypatch.setattr(dp_vocab_parallel, "_EMBED_ROWS", None)
    monkeypatch.setattr(
        dp_vocab_parallel,
        "_build_embed_rows_op",
        lambda vocab_size, max_tokens: ("op", vocab_size, max_tokens),
    )
    # Rank r on device ids[r], as on a tpu7x host.
    layout = SimpleNamespace(device_ids=(0, 1, 4, 5, 6, 7, 2, 3))
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: "world")
    monkeypatch.setattr(mesh_utils, "get_cp_group_layout", lambda group: layout)
    monkeypatch.setattr(ep_mesh, "ep_device_ids", lambda: layout.device_ids)
    monkeypatch.setattr(ep_mesh, "_MESH_CACHE", {})
    for i, order in enumerate(orders):
        ep_mesh._MESH_CACHE[(f"ep{i}", order)] = object()
    warnings = []
    monkeypatch.setattr(
        dp_vocab_parallel.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )

    dp_vocab_parallel.prebuild_embed_rows(model, max_tokens=128, vllm_config=config)

    armed = dp_vocab_parallel._EMBED_ROWS
    assert armed == ((("op", VOCAB, 128), VOCAB) if built else None)
    # An EP mesh out of rank order: the warning names the switch that keeps
    # EP meshes in rank order.
    named = any("MOE_FUSED_EP_SORTED_GATHER=1" in w for w in warnings)
    assert named is (bool(orders) and not built)
    # A quantized table is skipped with a warning that says why.
    skipped = [w for w in warnings if "skips an embedding" in w]
    quantized = any(isinstance(m.quant_method, _OtherEmbeddingMethod) for m in model)
    assert skipped == (
        [
            f"TPU_DP_VOCAB_PARALLEL: {DP_VOCAB_EMBED_ROWS_KEY} skips an embedding "
            "with quant_method _OtherEmbeddingMethod; it reduce-scatters over DP."
        ]
        if quantized
        else []
    )


@pytest.mark.parametrize("dp_vocab", [False, True])
def test_prebuild_embed_rows_warns_with_nothing_over_dp(monkeypatch, dp_vocab):
    """The key on with no embedding sharded over DP logs that it does nothing,
    naming the key and TPU_DP_VOCAB_PARALLEL."""
    model = torch.nn.ModuleList([_over_tp()])
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", str(int(dp_vocab)))
    monkeypatch.setattr(dp_vocab_parallel, "_EMBED_ROWS", None)
    warnings = []
    monkeypatch.setattr(
        dp_vocab_parallel.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )

    dp_vocab_parallel.prebuild_embed_rows(
        model,
        max_tokens=128,
        vllm_config=SimpleNamespace(additional_config=EMBED_ROWS_ON),
    )

    assert dp_vocab_parallel._EMBED_ROWS is None
    assert len(warnings) == 1
    assert DP_VOCAB_EMBED_ROWS_KEY in warnings[0]
    assert f"TPU_DP_VOCAB_PARALLEL={int(dp_vocab)}" in warnings[0]


@pytest.mark.parametrize("value", ["true", 1, None])
def test_prebuild_embed_rows_refuses_a_non_bool_key(monkeypatch, value):
    """A non-bool value of the key fails at load like at startup."""
    config = SimpleNamespace(additional_config={DP_VOCAB_EMBED_ROWS_KEY: value})
    monkeypatch.setattr(dp_vocab_parallel, "_EMBED_ROWS", None)

    with pytest.raises(ValueError, match=DP_VOCAB_EMBED_ROWS_KEY):
        dp_vocab_parallel.prebuild_embed_rows(
            torch.nn.ModuleList([_over_dp(VocabParallelEmbedding)]),
            max_tokens=128,
            vllm_config=config,
        )


def test_embed_rows_ops_of_two_configs_keep_their_own_bodies(monkeypatch):
    """Each (vocab_size, max_tokens) build registers an op of its own name: a
    torch custom op registered under a taken name replaces the earlier one,
    which would then run the later build's body."""
    from torch.tpu import pallas

    from vllm_torchtpu.layers.core import dp_vocab_embedding

    names = []

    def jax_op(name, fn, **_kwargs):
        """torch_tpu's registration, torch.library.custom_op, of `fn` run on
        the CPU tensors."""

        def body(
            ids: torch.Tensor, table: torch.Tensor, start: torch.Tensor
        ) -> torch.Tensor:
            return fn(ids, table, start)

        names.append(name)
        return torch.library.custom_op(name, mutates_args=())(body)

    def lookup(ids, table, start, *, mesh, vocab_size, max_tokens):
        """The build's config as every output row."""
        return torch.tensor([vocab_size, max_tokens]).repeat(*ids.shape, 1)

    monkeypatch.setattr(pallas, "jax_op", jax_op)
    monkeypatch.setattr(pallas, "get_pallas_mesh", lambda **_kwargs: None)
    monkeypatch.setattr(dp_vocab_embedding, "owned_rows_lookup", lookup)
    groups = (SimpleNamespace(world_size=4), SimpleNamespace(world_size=2))
    monkeypatch.setattr(dp_vocab_parallel, "_groups", lambda: groups)
    # Through __wrapped__, so the builder's cache keeps no stand-in op.
    build = dp_vocab_parallel._build_embed_rows_op.__wrapped__
    first, second = build(VOCAB, 8), build(2 * VOCAB, 16)
    operands = (
        torch.zeros(1, 1, 3, dtype=torch.int32),
        torch.zeros(1, 1, 32, HIDDEN),
        torch.zeros(1, 1, 1, dtype=torch.int32),
    )

    assert first(*operands).reshape(-1, 2).tolist() == [[VOCAB, 8]] * 3
    assert second(*operands).reshape(-1, 2).tolist() == [[2 * VOCAB, 16]] * 3
    assert names == [
        f"pallas::dp_vocab_embed_rows_v{VOCAB}_t8",
        f"pallas::dp_vocab_embed_rows_v{2 * VOCAB}_t16",
    ]
