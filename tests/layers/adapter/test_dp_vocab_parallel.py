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
from vllm_torchtpu.layers.adapter import dp_vocab_parallel

VOCAB = 250  # pads to 256 = 8 shards of 32 at DP 4 x TP 2
HIDDEN = 16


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
    """Stock layers built through the TPU vocab patch, one per rank, each handed
    its rank's EP group."""
    layers = []
    for r in ranks:
        with (
            patch.dict(os.environ, {"TPU_DP_VOCAB_PARALLEL": "1"}),
            patch.object(dp_vocab_parallel, "group_for_new_layer", return_value=r.ep),
        ):
            layer = cls(VOCAB, HIDDEN, params_dtype=torch.float32)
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


@pytest.mark.parametrize("rows", [3, 8])
@pytest.mark.parametrize("dp, tp", [(4, 2), (2, 1)])
def test_lm_head_top_tokens_match_unsharded(dp, tp, rows):
    torch.manual_seed(7)
    table = torch.randn(VOCAB, HIDDEN)
    ranks = _layout(dp, tp)
    heads = _build(ParallelLMHead, ranks, table)
    processor = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)
    hidden = [torch.randn(rows, HIDDEN) for _ in range(dp)]
    # Force an exact tie on row 0 across two shards (token 5 vs token 100) to
    # verify ties resolve to the lowest token id, matching torch.argmax.
    table[100] = table[5]
    heads = _build(ParallelLMHead, ranks, table)

    out = _run_ranks(
        ranks,
        lambda r: dp_vocab_parallel.get_top_tokens(
            processor, hidden[r.dp_rank], heads[ranks.index(r)], None
        ),
    )

    for r, got in zip(ranks, out, strict=True):
        ref = (hidden[r.dp_rank] @ table.T).argmax(dim=-1).to(torch.int32)
        assert got.dtype == torch.int32
        assert got.shape == (rows,)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_draft_top_tokens_applies_deepseek_shared_head_norm():
    """DeepSeek/GLM-5.2 MTP drafts keep RMSNorm on shared_head; draft_top_tokens
    must apply shared_head(hidden) before projecting onto the DP-sharded head."""
    dp, tp, rows = 4, 2, 4
    torch.manual_seed(11)
    table = torch.randn(VOCAB, HIDDEN)
    ranks = _layout(dp, tp)
    heads = _build(ParallelLMHead, ranks, table)
    processor = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)
    # Non-uniform affine scaling so skipping shared_head would change argmax.
    scale_vec = torch.linspace(0.2, 3.0, HIDDEN)

    class _SharedHead(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            self.head = head

        def forward(self, x):
            return x * scale_vec

    class _Layer(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            self.shared_head = _SharedHead(head)

    drafts = [
        SimpleNamespace(
            model=SimpleNamespace(
                mtp_start_layer_idx=78,
                num_mtp_layers=1,
                layers=torch.nn.ModuleDict({"78": _Layer(heads[i])}),
                logits_processor=processor,
            )
        )
        for i in range(len(ranks))
    ]
    hidden = [torch.randn(rows, HIDDEN) for _ in range(dp)]
    out = _run_ranks(
        ranks,
        lambda r: dp_vocab_parallel.draft_top_tokens(
            drafts[ranks.index(r)], hidden[r.dp_rank], spec_step_idx=2
        ),
    )
    for r, got in zip(ranks, out, strict=True):
        ref = ((hidden[r.dp_rank] * scale_vec) @ table.T).argmax(dim=-1).to(torch.int32)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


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
    dp=4, ep=True, pp=1, pcp=1, dcp=1, spec=None, lora=None, runner="generate", mm=False
):
    pc = SimpleNamespace(
        data_parallel_size=dp,
        enable_expert_parallel=ep,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
    )
    return SimpleNamespace(
        parallel_config=pc,
        speculative_config=spec,
        lora_config=lora,
        model_config=SimpleNamespace(
            runner_type=runner, get_vocab_size=lambda: VOCAB, is_multimodal_model=mm
        ),
    )


def _group_for(
    monkeypatch, config=None, vocab=(VOCAB, None, 64), dp_size=4, ep_rank=None, env=()
):
    """group_for_new_layer for a table of `vocab` under `config` (default: an
    eligible DP x TP 2 layout), at DP rank 1, TP rank 0, with the flag and `env`
    set, and the EP rank dp-major unless given."""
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
        return ep, dp_vocab_parallel.group_for_new_layer(*vocab)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        pytest.param({}, "ep", id="eligible"),
        pytest.param({"env": [("TPU_DP_VOCAB_PARALLEL", "0")]}, None, id="flag_off"),
        pytest.param({"config": _config(dp=1)}, None, id="no_dp"),
        pytest.param({"config": _config(ep=False)}, None, id="no_ep"),
        pytest.param({"config": _config(pp=2)}, None, id="pipeline_parallelism"),
        pytest.param({"config": _config(pcp=2)}, None, id="prefill_context_parallel"),
        pytest.param({"config": _config(dcp=2)}, "ep", id="decode_context_parallel"),
        pytest.param({"config": _config(spec=object())}, "ep", id="spec_decoding"),
        pytest.param({"config": _config(lora=object())}, None, id="lora"),
        pytest.param({"config": _config(runner="pooling")}, None, id="pooling_model"),
        pytest.param({"config": _config(mm=True)}, None, id="multimodal_model"),
        pytest.param(
            {"env": [("TPU_GREEDY_TOP_TOKENS", "1")]}, "ep", id="greedy_top_tokens"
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
    + EP layout whose padded vocab splits over DP x TP; else None (vLLM's TP
    sharding), or an error for an EP group laid out other than ep_rank =
    dp_rank * tp_size + tp_rank."""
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
    # The vocab arguments reach the split check, positional ones included.
    assert group_for.call_args_list[0].args == (VOCAB, None, 32)
    assert group_for.call_args_list[1].args == (VOCAB, None, 64)
    assert group_for.call_count == 2
    for layer in untouched:
        assert not getattr(layer, dp_vocab_parallel.DP_VOCAB_ATTR, False)


def test_patched_init_lm_head_only_keeps_embedding_on_tp(monkeypatch):
    """Under TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY=1, only ParallelLMHead shards
    over the EP group; untied VocabParallelEmbedding stays on the TP group."""
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY", "1")
    vpe = "vllm.model_executor.layers.vocab_parallel_embedding"
    ranks = _layout(2, 1)
    with (
        patch.object(
            dp_vocab_parallel, "group_for_new_layer", return_value=ranks[0].ep
        ) as group_for,
        patch(f"{vpe}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{vpe}.get_tensor_model_parallel_world_size", return_value=1),
    ):
        embed = VocabParallelEmbedding(VOCAB, HIDDEN, params_dtype=torch.float32)
        head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float32)
    assert not getattr(embed, dp_vocab_parallel.DP_VOCAB_ATTR, False)
    assert getattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, False)
    assert head.parallel_group is ranks[0].ep
    assert group_for.call_count == 1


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


def test_glm_loop_packed_bf16_max_ties_and_boundaries():
    x = torch.full((9, 4840), -torch.inf, dtype=torch.bfloat16)
    x[1, 127:129] = -1
    x[2, -1] = torch.inf
    x[3, :2] = torch.tensor([-0.0, 0.0])
    x[4, :3] = torch.tensor([torch.inf, torch.nan, torch.nan])
    x[5, -1] = torch.finfo(x.dtype).min
    x[6, -2:] = torch.tensor([2.0, 2.0])
    x[7, 0] = -torch.nan
    x[8, 1] = torch.finfo(x.dtype).tiny
    bits, ids = dp_vocab_parallel._packed_bf16_max(x)
    values, ref = x.max(-1)
    assert ids.dtype == bits.dtype == torch.int32
    torch.testing.assert_close(ids.long(), ref)
    torch.testing.assert_close(
        bits.view(torch.float32), values.float(), rtol=0, atol=0, equal_nan=True
    )


def _glm_loop_config(dp):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
            tensor_parallel_size=2,
            data_parallel_size=dp,
            enable_expert_parallel=True,
        ),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=5),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("pipeline_parallel_size", 4),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 1),
        ("tensor_parallel_size", 1),
        ("data_parallel_size", 8),
        ("enable_expert_parallel", False),
        ("method", "eagle"),
        ("num_speculative_tokens", 1),
        ("TPU_GREEDY_TOP_TOKENS", False),
        ("TPU_DP_VOCAB_PARALLEL", False),
    ],
)
def test_glm_loop_packed_top_tokens_opt_out(field, value):
    config = _glm_loop_config(16)
    settings = dict(TPU_GREEDY_TOP_TOKENS=True, TPU_DP_VOCAB_PARALLEL=True)
    if field in settings:
        settings[field] = value
    elif hasattr(config.parallel_config, field):
        setattr(config.parallel_config, field, value)
    else:
        setattr(config.speculative_config, field, value)
    target_processor = _TPU(154880)
    draft_processor = _TPU(154880)
    with patch.multiple(dp_vocab_parallel.envs, **settings):
        dp_vocab_parallel.configure_glm_loop_top_tokens(
            target_processor, config, draft=False
        )
        dp_vocab_parallel.configure_glm_loop_top_tokens(
            draft_processor, config, draft=True
        )
    assert target_processor._glm_loop_packed_rows is None
    if field == "TPU_GREEDY_TOP_TOKENS" and value is False:
        # Draft greedy argmax stays on _packed_bf16_max even without
        # TPU_GREEDY_TOP_TOKENS (non-greedy target serving).
        assert draft_processor._glm_loop_packed_rows == 16
    else:
        assert draft_processor._glm_loop_packed_rows is None


def test_dp_vocab_sample_cpu_matches_unsharded_and_tp_parity():
    dp, tp, rows = 4, 2, 6
    torch.manual_seed(17)
    table = torch.randn(VOCAB, HIDDEN)
    ranks = _layout(dp, tp)
    heads = _build(ParallelLMHead, ranks, table)
    processor = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)
    hidden = [torch.randn(rows, HIDDEN) for _ in range(dp)]
    temps = [torch.tensor([0.0, 1.0, 0.7, 1.0, 0.0, 1.2]) for _ in range(dp)]
    top_k = [torch.tensor([0, 0, 20, 0, 0, 50], dtype=torch.int32) for _ in range(dp)]
    top_p = [torch.tensor([1.0, 0.95, 0.9, 1.0, 1.0, 0.95]) for _ in range(dp)]
    drafts = [
        torch.tensor([3, 10, 25, -1, 7, 100], dtype=torch.int32) for _ in range(dp)
    ]
    seeds = [torch.tensor([100 + d, 200 + d], dtype=torch.int32) for d in range(dp)]
    owners = [
        SimpleNamespace(lm_head=heads[i], logits_processor=processor)
        for i in range(len(ranks))
    ]
    out = _run_ranks(
        ranks,
        lambda r: dp_vocab_parallel.dp_vocab_sample(
            owners[ranks.index(r)],
            hidden[r.dp_rank],
            temps[r.dp_rank],
            top_k[r.dp_rank],
            top_p[r.dp_rank],
            drafts[r.dp_rank],
            seeds[r.dp_rank],
        ),
    )
    for d in range(dp):
        o0, o1 = out[d * tp], out[d * tp + 1]
        torch.testing.assert_close(o0.sampled_tokens, o1.sampled_tokens)
        torch.testing.assert_close(o0.draft_probs, o1.draft_probs)
        torch.testing.assert_close(o0.recovered_tokens, o1.recovered_tokens)
        torch.testing.assert_close(o0.greedy_tokens, o1.greedy_tokens)
        ref_greedy = (hidden[d] @ table.T).argmax(dim=-1).to(torch.int32)
        torch.testing.assert_close(o0.greedy_tokens, ref_greedy)
        assert int(o0.sampled_tokens[0]) == int(ref_greedy[0])
        assert float(o0.draft_probs[3]) == 0.0


def test_resolve_dp_vocab_sample_owner_uniform_across_ep_ranks_with_added_vocab():
    """P0-3 regression: when a model has small added_vocab such that only a
    subset of EP ranks have shard_indices.num_added_elements > 0, every EP rank
    must uniformly reject (never split-admit and deadlock precompile)."""
    ranks = _layout(4, 2)

    class _Model(torch.nn.Module):
        def __init__(self, head, processor):
            super().__init__()
            self.lm_head = head
            self.logits_processor = processor

    # 1. No added vocab: every EP rank uniformly admits and registers its
    #    non-persistent logical ep_rank buffer on CPU as well as TPU.
    heads_clean = _build(ParallelLMHead, ranks, torch.randn(VOCAB, HIDDEN))
    proc_clean = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)
    admitted = [
        dp_vocab_parallel.resolve_dp_vocab_sample_owner(_Model(h, proc_clean))
        is not None
        for h in heads_clean
    ]
    assert admitted == [True] * len(ranks)
    for r, h in zip(ranks, heads_clean):
        buf = getattr(h, dp_vocab_parallel._EP_RANK_BUFFER_ATTR, None)
        assert isinstance(buf, torch.Tensor)
        assert buf.dtype == torch.int32
        assert int(buf.item()) == r.ep.rank_in_group
        assert dp_vocab_parallel._EP_RANK_BUFFER_ATTR in h._non_persistent_buffers_set

    # 2. Small added_vocab (4 tokens, padded to 64 across 8 EP ranks -> only
    #    a subset of ranks see rank-local num_added_elements > 0).
    total_vocab = VOCAB + 4
    heads_added = []
    for r in ranks:
        with (
            patch.dict(os.environ, {"TPU_DP_VOCAB_PARALLEL": "1"}),
            patch.object(dp_vocab_parallel, "group_for_new_layer", return_value=r.ep),
        ):
            head = ParallelLMHead(
                total_vocab,
                HIDDEN,
                org_num_embeddings=VOCAB,
                params_dtype=torch.float32,
            )
        heads_added.append(head)
    per_rank_added = [h.shard_indices.num_added_elements for h in heads_added]
    # Confirm the scenario actually splits rank-local num_added_elements.
    assert any(n > 0 for n in per_rank_added) and any(n == 0 for n in per_rank_added)
    proc_added = dp_vocab_parallel.TpuLogitsProcessor(total_vocab, org_vocab_size=VOCAB)
    admitted_added = [
        dp_vocab_parallel.resolve_dp_vocab_sample_owner(_Model(h, proc_added))
        is not None
        for h in heads_added
    ]
    assert admitted_added == [False] * len(ranks)
    for h in heads_added:
        assert not hasattr(h, dp_vocab_parallel._EP_RANK_BUFFER_ATTR)

    # Even if processor.vocab_size == org_vocab_size, head mismatch still rejects
    # uniformly across all EP ranks.
    admitted_head_only = [
        dp_vocab_parallel.resolve_dp_vocab_sample_owner(_Model(h, proc_clean))
        is not None
        for h in heads_added
    ]
    assert admitted_head_only == [False] * len(ranks)


def test_dp_vocab_sample_armed_op_validated_by_shape_signature():
    """Armed jax_op is bound to the lm_head instance, re-checked against
    (dp_size, tp_size, vocab_size, shard_vocab), and requires the registered
    logical ep_rank buffer (including on empty trailing shards)."""
    dp = SimpleNamespace(world_size=1, all_gather=lambda x, dim=0: x)
    tp = SimpleNamespace(world_size=1)
    group = SimpleNamespace(world_size=1)
    processor = dp_vocab_parallel.TpuLogitsProcessor(VOCAB)

    head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float32, disable_tp=True)
    setattr(head, dp_vocab_parallel.DP_VOCAB_ATTR, True)
    head.parallel_group = group
    # Simulate an empty trailing shard (vocab_start == vocab_end == VOCAB)
    # where vocab_start // shard_vocab would produce the wrong ep_rank.
    head.register_buffer(
        "org_vocab_start_index", torch.tensor(VOCAB, dtype=torch.int32)
    )
    head.register_buffer("org_vocab_end_index", torch.tensor(VOCAB, dtype=torch.int32))
    owner = SimpleNamespace(lm_head=head, logits_processor=processor)

    # Pre-arm with a STALE signature (shard_vocab=999) and verify dp_vocab_sample
    # ignores the stale op and builds a fresh one matching local.shape[-1].
    stale_calls = []
    fresh_calls = []

    def fake_op(name):
        def _run(*args):
            (stale_calls if name == "stale" else fresh_calls).append(args)
            rows = args[1].shape[1]
            return (
                torch.zeros((1, rows), dtype=torch.int32),
                torch.zeros((1, rows), dtype=torch.float32),
                torch.zeros((1, rows), dtype=torch.int32),
                torch.zeros((1, rows), dtype=torch.int32),
                torch.ones((1,), dtype=torch.int32),
            )

        return _run

    setattr(
        head,
        dp_vocab_parallel._DP_VOCAB_SAMPLE_OP_ATTR,
        ((1, 1, VOCAB, 999), fake_op("stale")),
    )

    class _TpuLikeTensor:
        """Minimal wrapper returning device.type == 'tpu' for local logits."""

        def __init__(self, t: torch.Tensor):
            self._t = t
            self.device = SimpleNamespace(type="tpu")
            self.shape = t.shape

        def reshape(self, *s):
            return self._t.reshape(*s)

    local = _TpuLikeTensor(torch.zeros((2, 32), dtype=torch.float32))
    temps_in = torch.tensor([0.7, 1.0], dtype=torch.float32)
    topk_in = torch.tensor([20, -1], dtype=torch.int32)
    topp_in = torch.tensor([0.9, 0.95], dtype=torch.float32)
    drafts_in = torch.tensor([5, -1], dtype=torch.int32)
    seed_in = torch.tensor([111, 222], dtype=torch.int32)

    # Missing _EP_RANK_BUFFER_ATTR must raise rather than silently computing
    # a wrong rank from vocab_start // shard_vocab on empty trailing shards.
    with (
        patch.object(dp_vocab_parallel, "_groups", return_value=(dp, tp)),
        patch.object(processor, "_apply_head", return_value=local),
        patch.object(
            dp_vocab_parallel, "_dp_vocab_sample_jax_op", return_value=fake_op("fresh")
        ),
        pytest.raises(RuntimeError, match="resolve_dp_vocab_sample_owner"),
    ):
        dp_vocab_parallel.dp_vocab_sample(
            owner,
            torch.zeros((2, HIDDEN)),
            temps_in,
            topk_in,
            topp_in,
            drafts_in,
            seed_in,
        )

    head.register_buffer(
        dp_vocab_parallel._EP_RANK_BUFFER_ATTR,
        torch.tensor(7, dtype=torch.int32),
        persistent=False,
    )
    with (
        patch.object(dp_vocab_parallel, "_groups", return_value=(dp, tp)),
        patch.object(processor, "_apply_head", return_value=local),
        patch.object(
            dp_vocab_parallel, "_dp_vocab_sample_jax_op", return_value=fake_op("fresh")
        ) as build_op,
    ):
        dp_vocab_parallel.dp_vocab_sample(
            owner,
            torch.zeros((2, HIDDEN)),
            temps_in,
            topk_in,
            topp_in,
            drafts_in,
            seed_in,
        )
    assert len(stale_calls) == 0
    assert len(fresh_calls) == 1
    build_op.assert_called_once_with(1, 1, VOCAB, 32)
    # Verify packed [1, R, 6] all_meta and logical ep_rank=7 operand.
    packed_meta = fresh_calls[0][1][0]
    assert packed_meta.shape == (2, 6)
    torch.testing.assert_close(packed_meta[:, 0].view(torch.float32), temps_in)
    torch.testing.assert_close(packed_meta[:, 1], topk_in)
    torch.testing.assert_close(packed_meta[:, 2].view(torch.float32), topp_in)
    torch.testing.assert_close(packed_meta[:, 3], drafts_in)
    assert packed_meta[:, 4].tolist() == [111, 111]
    assert packed_meta[:, 5].tolist() == [222, 222]
    ep_rank_arg = fresh_calls[0][4]
    assert ep_rank_arg.dtype == torch.int32
    assert ep_rank_arg.tolist() == [7]

    # Now arm with matching signature and confirm cached op is reused directly.
    setattr(
        head,
        dp_vocab_parallel._DP_VOCAB_SAMPLE_OP_ATTR,
        ((1, 1, VOCAB, 32), fake_op("stale")),
    )
    with (
        patch.object(dp_vocab_parallel, "_groups", return_value=(dp, tp)),
        patch.object(processor, "_apply_head", return_value=local),
        patch.object(dp_vocab_parallel, "_dp_vocab_sample_jax_op") as build_op2,
    ):
        dp_vocab_parallel.dp_vocab_sample(
            owner,
            torch.zeros((2, HIDDEN)),
            temps_in,
            topk_in,
            topp_in,
            drafts_in,
            seed_in,
        )
    assert len(stale_calls) == 1
    build_op2.assert_not_called()


@pytest.mark.parametrize("dp", [4, 16])
@pytest.mark.parametrize("draft,rows", [(False, 48), (True, 16), (True, 32)])
def test_glm_loop_packed_top_tokens_dispatch(dp, draft, rows):
    """Inspect the EP pair for source rank 1, duplicating it to mock the peers."""
    processor = _TPU(154880)
    ep = dp * 2
    width = 154880 // ep
    bounds = SimpleNamespace(org_vocab_start_index=width, org_vocab_end_index=2 * width)
    head = SimpleNamespace(
        parallel_group=SimpleNamespace(world_size=ep),
        shard_indices=bounds,
        org_vocab_start_index=torch.tensor(width),
        org_vocab_end_index=torch.tensor(2 * width),
        _tpu_dp_vocab=True,
    )
    group = SimpleNamespace(world_size=dp, all_gather=lambda x, dim: x.repeat(dp, 1))
    hidden = torch.zeros(rows, 6144, dtype=torch.bfloat16)
    local = torch.full((dp * rows, width), -1.0, dtype=torch.bfloat16)
    local[:, -1] = 0
    local[::rows, 0] = 0
    expected = torch.full((rows,), 2 * width - 1, dtype=torch.int64)
    expected[0] = width

    with (
        patch.multiple(
            dp_vocab_parallel.envs,
            TPU_DP_VOCAB_PARALLEL=True,
            TPU_GREEDY_TOP_TOKENS=True,
        ),
        patch.object(
            dp_vocab_parallel,
            "_groups",
            return_value=(group, SimpleNamespace(world_size=2)),
        ),
        patch.object(dp_vocab_parallel, "all_to_all", lambda send, _group: send),
        patch.object(processor, "_apply_head", return_value=local),
        patch.object(
            dp_vocab_parallel,
            "_packed_bf16_max",
            wraps=dp_vocab_parallel._packed_bf16_max,
        ) as packed,
    ):
        torch.testing.assert_close(processor.get_top_tokens(head, hidden), expected)
        packed.assert_not_called()
        dp_vocab_parallel.configure_glm_loop_top_tokens(
            processor, _glm_loop_config(dp), draft=draft
        )
        torch.testing.assert_close(processor.get_top_tokens(head, hidden), expected)
        packed.assert_called_once()
        processor.scale = 2.0
        torch.testing.assert_close(processor.get_top_tokens(head, hidden), expected)
        packed.assert_called_once()


@pytest.mark.parametrize("dp", [4, 16])
def test_glm_loop_packed_dynamic_mtp_trace(dp):
    """The fused draft trace must be valid for every vLLM compile bucket."""
    from vllm_torchtpu.compilation import shape_variants

    processor = _TPU(154880)
    width = 154880 // (dp * 2)
    group = SimpleNamespace(world_size=dp, all_gather=lambda x, dim: x.repeat(dp, 1))
    tp = SimpleNamespace(world_size=2)
    bounds = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=width)
    head = SimpleNamespace(
        parallel_group=SimpleNamespace(world_size=dp * 2),
        shard_indices=bounds,
        _tpu_dp_vocab=True,
    )
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def forward(x):
        return dp_vocab_parallel.get_top_tokens(processor, x, head, None)

    with (
        patch.multiple(
            dp_vocab_parallel.envs,
            TPU_DP_VOCAB_PARALLEL=True,
            TPU_GREEDY_TOP_TOKENS=True,
        ),
        patch.object(dp_vocab_parallel, "_groups", lambda: (group, tp)),
        patch.object(dp_vocab_parallel, "all_to_all", lambda send, _group: send),
        patch.object(
            processor, "_apply_head", lambda h, x, b: x[:, :1].expand(-1, width)
        ),
    ):
        dp_vocab_parallel.configure_glm_loop_top_tokens(
            processor, _glm_loop_config(dp), draft=True
        )
        x = torch.ones(16, 6144, dtype=torch.bfloat16)
        torch._dynamo.maybe_mark_dynamic(x, 0)
        ids = torch.compile(forward, fullgraph=True, backend=backend, dynamic=False)(x)
        assert ids.shape == (16,) and not ids.any()
    (graph,) = graphs
    assert "amax" in graph.code
    shape_env = shape_variants.trace_shape_env(graph)
    assert shape_env is not None and shape_env.var_to_range
    for size in (16, 32, 48, 1024):
        assert shape_variants.unsupported_reason(shape_env, size) is None
