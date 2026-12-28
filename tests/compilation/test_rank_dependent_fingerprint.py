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
"""A graph calling a rank-dependent op gets a per-rank fingerprint."""

import pytest
import torch
import torch.distributed as dist
import torch.fx as fx

# Registers torch.ops.vllm.sequence_parallel_chunk_impl, the custom op that
# vLLM's `sequence_parallel_chunk` calls.
import vllm.model_executor.models.utils  # noqa: F401

from vllm_torchtpu.compilation import graph_fingerprint as gf


class SP(torch.nn.Module):
    """Calls the real op, as a traced model graph does: an upstream rename
    fails here instead of silently dropping the rank salt."""

    def forward(self, x):
        return torch.ops.vllm.sequence_parallel_chunk_impl(x) + 1


class Plain(torch.nn.Module):
    def forward(self, x):
        return x + 1


def _fp(module, monkeypatch, rank):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    return gf._graph_fingerprint(fx.symbolic_trace(module))


def test_rank_dependent_graph_fingerprint_differs_per_rank(monkeypatch):
    gm = fx.symbolic_trace(SP())
    assert gf.graph_is_rank_dependent(gm)
    assert _fp(SP(), monkeypatch, 0) != _fp(SP(), monkeypatch, 3)


def test_other_graphs_keep_one_fingerprint(monkeypatch):
    assert not gf.graph_is_rank_dependent(fx.symbolic_trace(Plain()))
    assert _fp(Plain(), monkeypatch, 0) == _fp(Plain(), monkeypatch, 3)


def test_a_name_with_the_op_fragment_is_not_rank_dependent(monkeypatch):
    """The salt keys on the op a call node runs, not on text in the code: an
    input named after the op leaves the fingerprint the same on every rank."""

    class NamedLikeTheOp(torch.nn.Module):
        def forward(self, sequence_parallel_chunk):
            return sequence_parallel_chunk + 1

    gm = fx.symbolic_trace(NamedLikeTheOp())
    assert "sequence_parallel_chunk" in gm.code
    assert not gf.graph_is_rank_dependent(gm)
    assert _fp(NamedLikeTheOp(), monkeypatch, 0) == _fp(
        NamedLikeTheOp(), monkeypatch, 3
    )


def test_marked_schema_prefix_is_rank_dependent(monkeypatch):
    """A model directory marks its own per-rank custom ops by schema prefix."""

    @torch.library.custom_op("fingerprint_test::rank_kernel_seg", mutates_args=())
    def rank_kernel(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    class Marked(torch.nn.Module):
        def forward(self, x):
            return torch.ops.fingerprint_test.rank_kernel_seg(x) + 1

    assert not gf.graph_is_rank_dependent(fx.symbolic_trace(Marked()))
    monkeypatch.setattr(gf, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    gf.mark_rank_dependent("fingerprint_test::rank_kernel_")
    assert gf.graph_is_rank_dependent(fx.symbolic_trace(Marked()))
    assert _fp(Marked(), monkeypatch, 0) != _fp(Marked(), monkeypatch, 3)
    assert _fp(Plain(), monkeypatch, 0) == _fp(Plain(), monkeypatch, 3)


def test_unmarked_custom_op_is_not_rank_dependent(monkeypatch):
    """Once a prefix is registered, _schema_is_rank_dependent must still
    return False for a custom op not under that prefix."""

    @torch.library.custom_op("fingerprint_test::rank_kernel_a", mutates_args=())
    def rank_kernel_a(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @torch.library.custom_op("other_ns::unmarked_op", mutates_args=())
    def unmarked_op(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    class MarkedOp(torch.nn.Module):
        def forward(self, x):
            return torch.ops.fingerprint_test.rank_kernel_a(x) + 1

    class UnmarkedOp(torch.nn.Module):
        def forward(self, x):
            return torch.ops.other_ns.unmarked_op(x) + 1

    monkeypatch.setattr(gf, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    gf.mark_rank_dependent("fingerprint_test::rank_kernel_")

    # Marked op: rank-dependent
    assert gf.graph_is_rank_dependent(fx.symbolic_trace(MarkedOp()))
    assert _fp(MarkedOp(), monkeypatch, 0) != _fp(MarkedOp(), monkeypatch, 3)

    # Unmarked op: not rank-dependent, even with a prefix registered
    assert not gf.graph_is_rank_dependent(fx.symbolic_trace(UnmarkedOp()))
    assert _fp(UnmarkedOp(), monkeypatch, 0) == _fp(UnmarkedOp(), monkeypatch, 3)


@pytest.mark.parametrize(
    "schema_prefix",
    [
        "fingerprint_test.rank_kernel_",  # no "::"
        "::rank_kernel_",  # empty namespace
        "fingerprint_test::",  # empty name prefix
        "fingerprint_test::rank::kernel_",  # extra "::"
        "::",
    ],
)
def test_mark_rank_dependent_needs_a_schema_prefix(monkeypatch, schema_prefix):
    monkeypatch.setattr(gf, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    with pytest.raises(ValueError, match="schema-name prefix"):
        gf.mark_rank_dependent(schema_prefix)
    assert not gf._RANK_DEPENDENT_SCHEMA_PREFIXES


@pytest.mark.parametrize(
    "op_name",
    [
        "rpa_dcp_cache_test0",
        "rpa_dcp_new_test0",
    ],
)
def test_rpa_dcp_ops_share_fingerprint_across_ranks(monkeypatch, op_name):
    """`pallas::rpa_dcp_*` ops take `cp_rank_arr` as a runtime `int32 [1]`
    tensor, so all DCP ranks share one graph fingerprint."""
    schema = f"pallas::{op_name}"

    @torch.library.custom_op(schema, mutates_args=())
    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    class DcpGraph(torch.nn.Module):
        def forward(self, x):
            return getattr(torch.ops.pallas, op_name)(x)

    monkeypatch.setattr(gf, "_RANK_DEPENDENT_SCHEMA_PREFIXES", set())
    gm = fx.symbolic_trace(DcpGraph())
    assert not gf.graph_is_rank_dependent(gm)
    assert _fp(DcpGraph(), monkeypatch, 0) == _fp(DcpGraph(), monkeypatch, 1)
