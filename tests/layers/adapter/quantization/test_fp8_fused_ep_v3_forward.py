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
"""The FP8 MoE method's fused EP v3 forward: which path each step takes.

A layer fused EP v3 armed takes the fused kernel for a step at or above the
kernel's gate. Below it, and on a replicated step under tensor parallelism,
the method runs vLLM's EP dispatch, then the few-token scores op when it
serves the layer, else the routed grouped path, then the EP combine.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import (
    fused_moe_ep_v3,
    sequence_parallel,
    small_all_reduce_op,
    token_padding,
)
from vllm_torchtpu.layers.adapter.quantization import fp8, moe_lowtok_scores

pytestmark = pytest.mark.cpu_test

GATE = 64


class _Unread:
    """A row count that fails the test if the gate compares against it."""

    def __ge__(self, other):
        raise AssertionError("the row count was compared against the gate")


@pytest.mark.parametrize(
    "tp, sp_active, min_rows, rows, takes",
    [
        (1, False, 0, GATE - 1, False),
        (1, False, 0, GATE, True),
        # A replicated step under TP stays off the kernel, whatever its rows.
        (2, False, 0, 4 * GATE, False),
        # Every sequence-parallel step already has gate rows per rank: settled
        # without reading the traced row count.
        (2, True, 2 * GATE, _Unread(), True),
        (2, True, GATE, GATE - 1, False),
        (2, True, GATE, GATE, True),
    ],
)
def test_fused_kernel_takes(monkeypatch, tp, sp_active, min_rows, rows, takes):
    monkeypatch.setattr(fused_moe_ep_v3, "tensor_parallel_size", lambda: tp)
    monkeypatch.setattr(sequence_parallel, "is_active", lambda: sp_active)
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *args: min_rows)
    assert fp8._fused_kernel_takes(rows, GATE) is takes


class _EpGroup:
    def __init__(self):
        self.calls = []

    def dispatch_router_logits(self, x, logits, sequence_parallel_flag):
        self.calls.append(("dispatch", x.shape[0], sequence_parallel_flag))
        return x, logits

    def combine(self, out, sequence_parallel_flag):
        self.calls.append(("combine", out.shape[0], sequence_parallel_flag))
        return out


def _identity(out):
    return out


def _setenv(monkeypatch, name: str, value: str) -> None:
    """Sets an envs.py variable through the environment, so the forward reads
    it through envs.py's own reader. A plain module attribute that an earlier
    test's monkeypatch.setattr left on envs.py (older pytest releases restore
    the value getattr returned) would hide that reader, so it is dropped for
    this test."""
    if name in vars(envs):
        monkeypatch.delattr(envs, name)
    monkeypatch.setenv(name, value)


@pytest.fixture
def v3(monkeypatch):
    """An FP8 MoE method whose layer fused EP v3 armed, with the kernel, the
    EP group, the scores op and the grouped path recorded, not run."""
    import vllm.distributed.parallel_state as parallel_state

    calls = SimpleNamespace(fused=[], scores=[], grouped=[], ep=_EpGroup())

    def fused(x, *args):
        calls.fused.append(x.shape[0])
        return torch.zeros_like(x)

    def scores(op, layer, x, logits):
        calls.scores.append(x.shape[0])
        return torch.zeros_like(x)

    def grouped(**kwargs):
        calls.grouped.append(kwargs["hidden_states"].shape[0])
        return torch.zeros_like(kwargs["hidden_states"])

    _setenv(monkeypatch, "USE_MOE_FUSED_EP_KERNEL", "1")
    _setenv(monkeypatch, "TPU_MOE_SKIP_PADDED_TOKENS", "0")
    monkeypatch.setattr(fused_moe_ep_v3, "_OP", object())
    monkeypatch.setattr(fused_moe_ep_v3, "fused_moe_ep", fused)
    monkeypatch.setattr(fused_moe_ep_v3, "step_min_tokens", lambda: GATE)
    monkeypatch.setattr(fused_moe_ep_v3, "retain_fused_ep_graph_inputs", _identity)
    monkeypatch.setattr(small_all_reduce_op, "retain", _identity)
    monkeypatch.setattr(token_padding, "retain_padding_graph_input", _identity)
    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: calls.ep)
    monkeypatch.setattr(moe_lowtok_scores, "apply", scores)
    monkeypatch.setattr(fp8, "fused_moe_gmm", grouped)
    monkeypatch.setattr(
        fp8.moe_routing,
        "route",
        lambda layer, x, logits, **kwargs: (
            torch.ones(x.shape[0], 2),
            torch.zeros(x.shape[0], 2, dtype=torch.int32),
        ),
    )
    method = object.__new__(fp8.VllmFp8MoEMethodTPU)
    method._tpu_activation_str = "silu"
    method._tpu_fused_ep_eligible = True
    calls.method = method
    return calls


def _layer(sequence_parallel_flag):
    return SimpleNamespace(
        w13_weight=torch.zeros(2, 8, 16),
        w2_weight=torch.zeros(2, 8, 8),
        w13_weight_scale_inv=torch.ones(2, 1, 1, 16),
        w2_weight_scale_inv=torch.ones(2, 1, 1, 8),
        _experts_start=torch.zeros((), dtype=torch.int32),
        _lowtok_has_copies=False,
        _lowtok_fused_op=None,
        moe_config=SimpleNamespace(
            is_sequence_parallel=sequence_parallel_flag, experts_per_token=2
        ),
    )


# The DP4 x TP2 decode leg of the entry p01-dp4tp2-4p3d-c600.yaml: fused EP v3,
# tpu_collectives.small_all_reduce on, padded-row skipping, and in this tree a
# sequence-parallel row threshold of 0, so every step is sliced over TP and the
# step gate (32 rows per rank at this layout) decides the MoE path per bucket.
DP4_TP2_EP_RANKS = tuple(range(8))
DP4_TP2_DP_RANKS = (1, 3, 5, 7)
DP4_TP2_TP_RANKS = (4, 5)
# The leg's compile sizes up to 128 tokens, as rows per rank of a sliced step.
DP4_TP2_ROWS_PER_RANK = (4, 8, 12, 16, 24, 32, 36, 40, 48, 56, 64)


class _Group:
    """A model-parallel group whose collectives give the real ones' shapes: an
    all-gather stacks the ranks' blocks, a reduce-scatter sums them. Its
    all-reduce takes the TPU communicator's route through the small
    collectives (``TpuDeviceCommunicator.all_reduce``)."""

    def __init__(self, ranks):
        self.ranks = list(ranks)
        self.world_size = len(self.ranks)

    def all_gather(self, x, dim=0):
        return torch.cat([x] * self.world_size, dim=dim)

    def reduce_scatter(self, x, dim=0):
        return torch.stack(x.chunk(self.world_size, dim=dim)).sum(0)

    def all_reduce(self, x):
        return small_all_reduce_op.all_reduce_or(x, self.ranks, lambda t: t * 1)


def _read(t, out):
    """A zero that reads ``t``, added to ``out``: what a kernel operand or a
    retained buffer contributes to a graph's inputs."""
    value = t.reshape(-1)[0].to(out.dtype)
    return out + (value - value)


def _not_at_this_layout(*_args):
    raise AssertionError("a small-collectives kernel ran at DP4 x TP2")


@pytest.fixture
def dp4_tp2_leg(monkeypatch):
    """The FP8 method's forward on that leg, as the loaders and prebuilds leave
    it, with only the kernels, the router and the collectives standing in:
    each stand-in reads every tensor the real one takes. Returns
    (method, layer, step), where step runs the attention output projection's
    TP all-reduce and the MoE layer, the parts of one compiled piece that can
    read the small collectives' rank buffer."""
    import vllm.distributed.parallel_state as parallel_state

    from vllm_torchtpu.distributed import pcp, tpu_communicator

    for name, value in (
        ("USE_MOE_FUSED_EP_KERNEL", True),
        ("TPU_MOE_SKIP_PADDED_TOKENS", True),
        ("TPU_MOE_SEQUENCE_PARALLEL", True),
    ):
        monkeypatch.setitem(vars(envs), name, value)
    monkeypatch.setattr(sequence_parallel, "parallel_layout", lambda *_a: (4, 2))
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", True)

    def kernel(*operands):
        out = operands[0] * 1
        for operand in operands[1:]:
            out = _read(operand, out)
        return out

    for name, value in (
        ("_OP", kernel),
        ("_TP_SIZE", 2),
        ("_EP_SIZE", 8),
        ("_SKIP_PADDED_TOKENS", True),
        # prebuild_fused_moe_ep's shape: [[mesh index]].
        ("_RANK_BUFFER", torch.tensor([[5]], dtype=torch.int32)),
        ("_EXPERT_ORDER", torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])),
    ):
        monkeypatch.setattr(fused_moe_ep_v3, name, value)
    for name, value in (
        ("_RANK", torch.tensor([5], dtype=torch.int32)),
        ("_MESH_RANKS", DP4_TP2_EP_RANKS),
        ("_CORES", 8),
        ("_DP_COMBINE", False),
        ("_AR_OP", _not_at_this_layout),
        ("_RS_OP", _not_at_this_layout),
    ):
        monkeypatch.setattr(small_all_reduce_op, name, value)
    ep, dp, tp = (
        _Group(DP4_TP2_EP_RANKS),
        _Group(DP4_TP2_DP_RANKS),
        _Group(DP4_TP2_TP_RANKS),
    )
    monkeypatch.setattr(tpu_communicator, "get_ep_group", lambda: ep)
    monkeypatch.setattr(tpu_communicator, "get_dp_group", lambda: dp)
    monkeypatch.setattr(tpu_communicator, "get_tp_group", lambda: tp)
    communicator = object.__new__(tpu_communicator.TpuDeviceCommunicator)
    # __init__ reads tpu_moe_packed_dispatch from the config; unset, it is off.
    communicator._packed_dispatch = False
    coordinator = SimpleNamespace(
        dispatch_router_logits=communicator.dispatch_router_logits,
        combine=communicator.combine,
    )
    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: coordinator)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: dp)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: None)

    def route(layer, x, logits, **kwargs):
        weights, ids = torch.topk(logits.float(), 2)
        return weights.softmax(-1), ids.to(torch.int32)

    def grouped(**kwargs):
        out = kwargs["hidden_states"] * 1
        for name in ("w1", "w2", "w1_scale", "w2_scale", "topk_weights", "topk_ids"):
            out = _read(kwargs[name], out)
        return _read(kwargs["experts_start"], out)

    monkeypatch.setattr(fp8.moe_routing, "route", route)
    monkeypatch.setattr(fp8, "fused_moe_gmm", grouped)
    method = object.__new__(fp8.VllmFp8MoEMethodTPU)
    method._tpu_activation_str = "silu"
    method._tpu_fused_ep_eligible = True
    method._use_adaptive_fused_moe = False
    method._moe_lowtok_scores_op = None
    method._gmm_primary_experts = None
    layer = _layer(True)
    # As the runner makes it with fused EP v3 skipping padded rows and
    # sequence-parallel MoE (this rank is TP rank 0).
    padding = token_padding.TokenPaddingState.create(
        512,
        "cpu",
        track_valid_tokens=True,
        sequence_parallel_rank=0,
        sequence_parallel_size=2,
    )

    def step(h, x, logits):
        h = tp.all_reduce(h)
        return h, method.apply_monolithic(layer, x, logits)

    with token_padding.use_padding_state(padding):
        yield method, layer, step


def test_dp4_tp2_warmup_buckets_hand_over_with_the_small_collectives_armed(
    dp4_tp2_leg,
):
    """At DP4 x TP2 with the small collectives armed, a bucket of fewer than
    32 rows per rank takes vLLM's dispatch and combine and a larger one fused
    EP v3, so the warmup traces each side once and hands buckets between the
    two traces. It does so only if both traces lift the same buffers: the
    fused side reads the small collectives' rank buffer (``retain``), and at
    this layout neither the EP combine nor the TP all-reduce does, so the
    other side must read it too. Each bucket is traced by Dynamo inside the
    warmup and the warmup's own hand-over check takes the other side's graph."""
    import torch._dynamo

    from vllm_torchtpu.compilation import shape_variants

    _, _, step = dp4_tp2_leg
    graphs = []

    def capture(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    try:
        compiled = torch.compile(step, backend=capture, fullgraph=True)
        with shape_variants.warmup():
            for rows in DP4_TP2_ROWS_PER_RANK:
                h = torch.zeros(rows, 8, dtype=torch.bfloat16)
                x = torch.zeros(rows, 8, dtype=torch.bfloat16)
                logits = torch.zeros(rows, 8)
                for t in (h, x, logits):
                    torch._dynamo.maybe_mark_dynamic(t, 0)
                compiled(h, x, logits)
    finally:
        torch._dynamo.reset()

    def ops(graph):
        return {
            getattr(node.target, "__name__", str(node.target))
            for node in graph.graph.nodes
            if node.op in ("call_function", "call_method")
        }

    # One trace per side of the step gate: the fused kernel reorders the
    # experts' logits, the other side gathers the rows over the EP group.
    assert len(graphs) == 2, [sorted(ops(g)) for g in graphs]
    assert ["index_select" in ops(g) for g in graphs] == [False, True]
    assert ["cat" in ops(g) for g in graphs] == [True, False]
    session = shape_variants.BucketExecutables()
    session.put(None, "piece", graphs[0], graphs[0].forward)
    assert session.get(None, "piece", graphs[1]) is not None
    session.put(None, "piece", graphs[1], graphs[1].forward)
    assert session.get(None, "piece", graphs[0]) is not None


def _read_every_operand(*operands):
    """A kernel or op stand-in that reads every tensor it is given."""
    out = operands[0] * 1
    for operand in operands[1:]:
        out = _read(operand, out)
    return out


def test_dp4_tp2_warmup_hands_over_across_the_fused_few_token_branch(
    monkeypatch, dp4_tp2_leg
):
    """With the fused few-token op armed too and a scores op on the layer, the
    v3 forward at DP4 x TP2 has three paths: a replicated step (one below a
    sequence-parallel row threshold) takes the fused few-token op, a sliced
    step below the gate takes vLLM's dispatch, the scores op and the combine,
    and a larger sliced step takes fused EP v3. The warmup traces each path
    once and hands buckets between all three only if each reads the same
    buffers: the fused few-token op takes fused EP v3's rank buffer, which
    every branch reads, and its branch retains the small collectives'."""
    import torch._dynamo

    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.layers.adapter import moe_lowtok_fused_op

    method, layer, step = dp4_tp2_leg
    for name, value in (
        ("_ARMED", True),
        ("_DP", 4),
        ("_TP", 2),
    ):
        monkeypatch.setattr(moe_lowtok_fused_op, name, value)
    # The op maybe_prebuild keeps on the layer, which the forward calls.
    layer._lowtok_fused_op = _read_every_operand
    method._moe_lowtok_scores_op = _read_every_operand
    graphs = []

    def capture(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    try:
        compiled = torch.compile(step, backend=capture, fullgraph=True)
        with shape_variants.warmup():
            for rows in (4, 8, 12, 16, 24, 32, 48, 64):
                # Replicated below 16 rows, sliced from there.
                sequence_parallel._ACTIVE = rows >= 16
                h = torch.zeros(rows, 8, dtype=torch.bfloat16)
                x = torch.zeros(rows, 8, dtype=torch.bfloat16)
                logits = torch.zeros(rows, 8)
                for t in (h, x, logits):
                    torch._dynamo.maybe_mark_dynamic(t, 0)
                compiled(h, x, logits)
    finally:
        torch._dynamo.reset()

    def ops(graph):
        return {
            getattr(node.target, "__name__", str(node.target))
            for node in graph.graph.nodes
            if node.op in ("call_function", "call_method")
        }

    # The fused few-token op neither gathers the rows nor reorders the
    # experts' logits; the dispatch side gathers; fused EP v3 reorders.
    assert len(graphs) == 3, [sorted(ops(g)) for g in graphs]
    assert [("cat" in ops(g), "index_select" in ops(g)) for g in graphs] == [
        (False, False),
        (True, False),
        (False, True),
    ]
    for stored in graphs:
        for current in graphs:
            if current is stored:
                continue
            session = shape_variants.BucketExecutables()
            session.put(None, "piece", stored, stored.forward)
            assert session.get(None, "piece", current) is not None


def _compile_once(fn, rows, *widths):
    """The one graph Dynamo traces for ``fn`` at ``rows`` rows, with the row
    dimension dynamic and no warmup session: how a speculative drafter is
    compiled, once for every bucket."""
    import torch._dynamo

    graphs = []

    def capture(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=capture, fullgraph=True)
        inputs = [torch.zeros(rows, width, dtype=dtype) for width, dtype in widths]
        for t in inputs:
            torch._dynamo.maybe_mark_dynamic(t, 0)
        compiled(*inputs)
    finally:
        torch._dynamo.reset()
    assert len(graphs) == 1
    return graphs[0]


@pytest.mark.parametrize(
    "tp, min_rows, reads",
    [(1, 0, True), (2, 0, True), (2, 2 * GATE, False)],
    ids=["no_tp", "tp_below_the_gate", "tp_at_the_gate"],
)
def test_the_step_gate_guards_the_token_count_while_it_reads_rows(
    monkeypatch, tp, min_rows, reads
):
    """While fused_moe_ep_v3.step_gate_reads_rows holds (always without
    tensor parallelism, and under it while a sliced step can have fewer rows
    per rank than the gate), a graph traced once through the step gate
    serves only its own side of the gate: a bucket on the other side is
    refused, and outside a warmup runnable_for raises. Once it does not hold,
    the gate is settled without the row count and the graph serves both."""
    from vllm_torchtpu.compilation import shape_variants

    monkeypatch.setattr(fused_moe_ep_v3, "tensor_parallel_size", lambda: tp)
    monkeypatch.setattr(fused_moe_ep_v3, "step_min_tokens", lambda *args: GATE)
    monkeypatch.setattr(sequence_parallel, "is_active", lambda: True)
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *args: min_rows)
    assert fused_moe_ep_v3.step_gate_reads_rows(tp) is reads

    def step(x):
        if fp8._fused_kernel_takes(x.shape[0], GATE):
            return x * 2
        return x + 1

    graph = _compile_once(step, GATE // 2, (8, torch.float32))
    reason = shape_variants.unsupported_reason(
        shape_variants.trace_shape_env(graph), GATE
    )
    assert (reason is not None) is reads, reason
    if reads:
        with pytest.raises(
            shape_variants.ShapeSpecializationError, match="cannot be served"
        ):
            shape_variants.runnable_for(None, "piece", graph, GATE)
    else:
        assert shape_variants.runnable_for(None, "piece", graph, GATE) is None


def test_a_drafter_compiled_once_is_refused_past_the_gate_with_v3_armed(
    dp4_tp2_leg, monkeypatch
):
    """The failure the MTP drafter hit on TPU, at this leg's layout with a
    drafter whose proposer does not record each draft's form (so the row
    threshold is 0 and the step gate, 32 rows per rank, reads the traced row
    count). A drafter is compiled once, outside shape_variants.warmup().
    Compiled at 16 rows per rank with fused EP v3 armed on its MoE layer, its
    graph is guarded below the gate, so the first bucket at the gate is
    refused: unsupported_reason names the guard and runnable_for raises
    ShapeSpecializationError. With the layer on vLLM's dispatch and combine,
    as prebuild leaves a drafter's layer at this layout, the same compile
    serves every bucket of the leg up to 128 tokens. (That side runs vLLM's
    EP dispatch and combine around the layer, as the MoE runner does for a
    layer that does not own its collectives: its padding mask is gathered
    over DP, so it needs the dispatched rows.)"""
    import vllm.distributed.parallel_state as parallel_state

    from vllm_torchtpu.compilation import shape_variants

    monkeypatch.setattr(sequence_parallel, "_HAS_DRAFTER", True)
    monkeypatch.setattr(sequence_parallel, "DRAFT_RECORDS_STEP_FORM", False)
    assert fused_moe_ep_v3.step_gate_reads_rows(2)
    method, _, step = dp4_tp2_leg
    widths = ((8, torch.bfloat16), (8, torch.bfloat16), (8, torch.float32))

    graph = _compile_once(step, 16, *widths)
    shape_env = shape_variants.trace_shape_env(graph)
    assert shape_variants.unsupported_reason(shape_env, 16) is None
    assert shape_variants.unsupported_reason(shape_env, 32) is not None
    with pytest.raises(
        shape_variants.ShapeSpecializationError, match="cannot be served"
    ):
        shape_variants.runnable_for(None, "piece", graph, 32)

    method._tpu_fused_ep_eligible = False

    def drafter_step(h, x, logits):
        ep = parallel_state.get_ep_group()
        x, logits = ep.dispatch_router_logits(x, logits, True)
        h, out = step(h, x, logits)
        return h, ep.combine(out, True)

    graph = _compile_once(drafter_step, 16, *widths)
    shape_env = shape_variants.trace_shape_env(graph)
    for rows in DP4_TP2_ROWS_PER_RANK:
        assert shape_variants.unsupported_reason(shape_env, rows) is None, rows
        assert shape_variants.runnable_for(None, "piece", graph, rows) is None


def test_the_fused_kernel_graph_keeps_the_copy_tables(monkeypatch, v3):
    """A layer with few-token copy tables: its other compiled shapes take the
    scores op, which reads the four tables, so a fused-kernel step's graph
    reads them too (``_retain_copy_tables``) and every compiled shape keeps the
    same graph inputs. Traced, with dead code dropped, each table still feeds
    the output."""
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(fused_moe_ep_v3, "tensor_parallel_size", lambda: 1)
    monkeypatch.setattr(
        fused_moe_ep_v3,
        "fused_moe_ep",
        lambda x, w13, w2, s13, s2, logits: x + logits[:, :1].to(x.dtype),
    )
    v3.method._moe_lowtok_scores_op = Mock(name="scores_op")

    def step(x, logits, tables, prim, copy, hot1h):
        layer = _layer(False)
        layer._lowtok_has_copies = True
        layer._lowtok_tables, layer._lowtok_prim = tables, prim
        layer._lowtok_copy, layer._lowtok_hot1h = copy, hot1h
        return v3.method.apply_monolithic(layer, x, logits)

    graph = make_fx(step)(
        torch.zeros(GATE, 8, dtype=torch.bfloat16),
        torch.zeros(GATE, 2),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(2, 4, dtype=torch.bool),
    ).graph
    graph.eliminate_dead_code()
    assert v3.fused == [] and v3.scores == []
    inputs = [node for node in graph.nodes if node.op == "placeholder"]
    assert [len(node.users) > 0 for node in inputs] == [True] * 6


@pytest.mark.parametrize(
    "tp, sp_active, min_rows, rows, scores_op, path",
    [
        (1, False, 0, GATE, False, "fused"),
        (1, False, 0, GATE - 1, True, "scores"),
        (1, False, 0, GATE - 1, False, "grouped"),
        # A replicated TP step is dispatched and combined, not fused.
        (2, False, 0, 4 * GATE, True, "scores"),
        # The threshold settles a sequence-parallel step at any row count.
        (2, True, 2 * GATE, 8, True, "fused"),
        (2, True, GATE, 8, True, "scores"),
    ],
)
def test_the_v3_forward_takes_one_path_per_step(
    monkeypatch, v3, tp, sp_active, min_rows, rows, scores_op, path
):
    monkeypatch.setattr(fused_moe_ep_v3, "tensor_parallel_size", lambda: tp)
    monkeypatch.setattr(sequence_parallel, "is_active", lambda: sp_active)
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *args: min_rows)
    v3.method._moe_lowtok_scores_op = Mock(name="scores_op") if scores_op else None
    flag = tp > 1
    x = torch.zeros(rows, 8, dtype=torch.bfloat16)
    out = v3.method.apply_monolithic(_layer(flag), x, torch.zeros(rows, 2))
    assert out.shape == x.shape
    taken = {
        "fused": v3.fused,
        "scores": v3.scores,
        "grouped": v3.grouped,
    }
    assert {name: calls for name, calls in taken.items() if calls} == {path: [rows]}
    if path == "fused":
        assert v3.ep.calls == []
    else:
        # The EP exchange brackets the per-rank path, with the layer's flag.
        assert v3.ep.calls == [("dispatch", rows, flag), ("combine", rows, flag)]


class _GatherTwo:
    """An EP group whose dispatch gathers two ranks' rows and whose combine
    returns this rank's half, so the rows before and after the combine have
    different counts."""

    def dispatch_router_logits(self, x, logits, sequence_parallel_flag):
        return torch.cat([x, x]), torch.cat([logits, logits])

    def combine(self, out, sequence_parallel_flag):
        return out[: out.shape[0] // 2]


@pytest.mark.parametrize("scores_op", [False, True], ids=["grouped", "scores"])
def test_a_step_below_the_gate_keeps_the_fused_ep_graph_inputs_once(
    monkeypatch, v3, scores_op
):
    """Below the gate the step is dispatched, served on the gathered rows and
    combined. The fused EP graph inputs are kept once, on the combined rows
    (retain_fused_ep_graph_inputs after the combine), not also on the
    gathered rows before it."""
    import vllm.distributed.parallel_state as parallel_state

    kept = []

    def retain(out):
        kept.append(out.shape[0])
        return out

    monkeypatch.setattr(fused_moe_ep_v3, "tensor_parallel_size", lambda: 1)
    monkeypatch.setattr(fused_moe_ep_v3, "retain_fused_ep_graph_inputs", retain)
    monkeypatch.setattr(parallel_state, "get_ep_group", _GatherTwo)
    v3.method._moe_lowtok_scores_op = Mock(name="scores_op") if scores_op else None
    rows = GATE - 1
    x = torch.zeros(rows, 8, dtype=torch.bfloat16)
    out = v3.method.apply_monolithic(_layer(False), x, torch.zeros(rows, 2))
    assert out.shape == x.shape
    assert (v3.scores if scores_op else v3.grouped) == [2 * rows]
    assert kept == [rows]


@pytest.mark.parametrize("skip_padded", ["0", "1"])
def test_the_v3_side_below_the_gate_makes_the_grouped_call_apply_monolithic_makes(
    monkeypatch, skip_padded
):
    """Below fused EP v3's gate, on the rows vLLM's EP dispatch gathered, the
    layer takes the routed grouped-matmul call apply_monolithic makes for a
    layer without a fused path: the same operands, with padded rows zeroed on
    the gathered rows (not as this rank's own), and no collective of its own.
    It takes no input_ids."""
    seen, zeroed = [], []

    def grouped(**kwargs):
        seen.append(kwargs)
        return kwargs["hidden_states"]

    def zero(ids, weights, is_local_tensor=False, is_sequence_parallel=False):
        zeroed.append(is_local_tensor)
        return ids, weights

    def route(layer, x, logits, **kwargs):
        weights, ids = torch.topk(logits.float(), 2)
        return weights.softmax(-1), ids.to(torch.int32)

    _setenv(monkeypatch, "TPU_MOE_SKIP_PADDED_TOKENS", skip_padded)
    # Off whatever the shell sets: it would send apply_monolithic down the
    # path with its own collectives.
    _setenv(monkeypatch, "TPU_MOE_FP8_ALL_GATHER", "0")
    monkeypatch.setattr(fp8, "fused_moe_gmm", grouped)
    pipelined = Mock(side_effect=AssertionError("a collective of its own"))
    monkeypatch.setattr(fp8, "pipelined_fused_moe_gmm", pipelined)
    monkeypatch.setattr(fp8, "enable_pipelined_collective_and_compute", lambda: False)
    monkeypatch.setattr(fp8.moe_routing, "route", route)
    monkeypatch.setattr(token_padding, "zero_routing_weights_for_padding", zero)
    monkeypatch.setattr(fused_moe_ep_v3, "retain_fused_ep_graph_inputs", _identity)
    method = object.__new__(fp8.VllmFp8MoEMethodTPU)
    method._tpu_activation_str = "silu"
    method._use_adaptive_fused_moe = False
    method._moe_lowtok_scores_op = None
    method._gmm_primary_experts = 2
    layer = _layer(False)
    x, logits = torch.randn(6, 8), torch.randn(6, 4)
    method.apply_monolithic_external_dispatch(layer, x, logits)
    method.apply_monolithic(layer, x, logits)
    below_gate, plain = seen
    assert below_gate.keys() == plain.keys()
    for name, value in plain.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(below_gate[name], value), name
        else:
            assert below_gate[name] == value, name
    assert plain["num_primary_experts"] == 2
    assert zeroed == ([False, False] if skip_padded == "1" else [])
    with pytest.raises(TypeError, match="input_ids"):
        method.apply_monolithic_external_dispatch(layer, x, logits, input_ids=None)
