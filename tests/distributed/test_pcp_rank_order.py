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
"""Tests for PCP/DCP group-order context manager."""

import pytest

from vllm_torchtpu.distributed import pcp_rank_order as order_mod

# --- pcp_topology_order ----------------------------------------------------


def test_context_manager_only_touches_axes_it_was_given():
    """Axes absent from the orders dict pass through untouched."""
    from vllm.distributed import parallel_state

    seen = {}
    original = parallel_state.init_model_parallel_group

    def _record(group_ranks, local_rank, backend, **kwargs):
        seen[kwargs.get("group_name")] = [list(g) for g in group_ranks]
        return None

    parallel_state.init_model_parallel_group = _record
    try:
        with order_mod.pcp_topology_order({"pcp": [[0, 1, 2, 3, 6, 7, 4, 5]]}):
            parallel_state.init_model_parallel_group(
                [[0, 1, 2, 3, 4, 5, 6, 7]], 0, "gloo", group_name="pcp"
            )
            parallel_state.init_model_parallel_group(
                [[0, 1, 2, 3, 4, 5, 6, 7]], 0, "gloo", group_name="tp"
            )
    finally:
        parallel_state.init_model_parallel_group = original

    assert seen["pcp"] == [[0, 1, 2, 3, 6, 7, 4, 5]]
    assert seen["tp"] == [[0, 1, 2, 3, 4, 5, 6, 7]]


def test_new_group_preserves_rank_order_only_for_replaced_axes():
    """new_group sorts by default, which would discard the resolved order.

    The wrapper keys off the axis, not the rank list: at tp=1 the replaced tp
    lanes are singletons and so are dcp, pp and dp, so matching on contents
    would catch axes vLLM built for itself.
    """
    import torch
    from vllm.distributed import parallel_state

    calls = []
    original_new_group = torch.distributed.new_group
    original_init = parallel_state.init_model_parallel_group

    # sort_ranks has to be a named parameter: pcp_topology_order inspects the
    # signature and refuses to run against a new_group that cannot preserve
    # the order, so a **kwargs-only double trips that guard instead of
    # exercising the wrapper.
    def _record_new_group(ranks=None, sort_ranks=True, **kwargs):
        calls.append(sort_ranks)
        return None

    def _fake_init(group_ranks, local_rank, backend, *args, **kwargs):
        # Stands in for the real thing, which is what calls new_group.
        for ranks in group_ranks:
            torch.distributed.new_group(ranks)

    orders = {
        "pcp": [[0, 1, 6, 7, 4, 5, 2, 3]],
        "tp": [[0], [1], [6], [7], [4], [5], [2], [3]],
    }
    singletons = [[r] for r in range(8)]
    seen = {}

    torch.distributed.new_group = _record_new_group
    parallel_state.init_model_parallel_group = _fake_init
    try:
        with order_mod.pcp_topology_order(orders):
            patched = parallel_state.init_model_parallel_group
            for axis, built in (
                ("tp", singletons),
                ("dcp", singletons),
                ("pcp", [list(range(8))]),
                ("pp", singletons),
                ("dp", singletons),
                ("ep", [list(range(8))]),
            ):
                calls.clear()
                patched(built, 0, "gloo", group_name=axis)
                seen[axis] = sorted({c for c in calls}, key=str)
    finally:
        torch.distributed.new_group = original_new_group
        parallel_state.init_model_parallel_group = original_init

    # The replaced axes skip the sort; everything vLLM builds for itself keeps
    # torch's default, so its groups are untouched.
    assert seen["pcp"] == [False], seen
    assert seen["tp"] == [False], seen
    for axis in ("dcp", "pp", "dp", "ep"):
        assert seen[axis] == [True], (axis, seen)

    assert torch.distributed.new_group is original_new_group


def test_new_group_is_not_wrapped_when_there_is_nothing_to_replace():
    import torch

    before = torch.distributed.new_group
    with order_mod.pcp_topology_order(None):
        assert torch.distributed.new_group is before
    assert torch.distributed.new_group is before


def test_raises_when_new_group_cannot_preserve_order():
    import torch

    original_new_group = torch.distributed.new_group
    torch.distributed.new_group = lambda ranks=None, backend=None: None
    try:
        with (
            pytest.raises(RuntimeError, match="no sort_ranks parameter"),
            order_mod.pcp_topology_order({"pcp": [[0, 1]]}),
        ):
            pass
    finally:
        torch.distributed.new_group = original_new_group


def test_context_manager_restores_the_original_function():
    """The patch must not outlive group construction."""
    from vllm.distributed import parallel_state

    before = parallel_state.init_model_parallel_group
    with order_mod.pcp_topology_order({"pcp": [[0, 1, 2, 3, 6, 7, 4, 5]]}):
        assert parallel_state.init_model_parallel_group is not before
    assert parallel_state.init_model_parallel_group is before


def test_context_manager_changes_no_group_without_orders():
    """Without orders the patch still installs, but replaces nothing.

    It is installed so that vLLM's own grouping is still logged, which is
    what a topology run gets diffed against.
    """
    from vllm.distributed import parallel_state

    seen = {}
    before = parallel_state.init_model_parallel_group

    def _record(group_ranks, local_rank, backend, **kwargs):
        seen[kwargs.get("group_name")] = [list(g) for g in group_ranks]
        return None

    parallel_state.init_model_parallel_group = _record
    try:
        with order_mod.pcp_topology_order(None):
            parallel_state.init_model_parallel_group(
                [[0, 1, 2, 3, 4, 5, 6, 7]], 0, "gloo", group_name="pcp"
            )
            parallel_state.init_model_parallel_group(
                [[0, 1], [2, 3]], 0, "gloo", group_name="tp"
            )
        # Restored even though nothing was replaced.
        assert parallel_state.init_model_parallel_group is _record
    finally:
        parallel_state.init_model_parallel_group = before

    assert seen["pcp"] == [[0, 1, 2, 3, 4, 5, 6, 7]]
    assert seen["tp"] == [[0, 1], [2, 3]]


def test_context_manager_replaces_both_axes():
    """pcp and tp are applied together -- that is what keeps them coherent."""
    from vllm.distributed import parallel_state

    seen = {}
    original = parallel_state.init_model_parallel_group

    def _record(group_ranks, local_rank, backend, **kwargs):
        seen[kwargs.get("group_name")] = [list(g) for g in group_ranks]
        return None

    orders = {
        "pcp": [[0, 6, 4, 2], [1, 7, 5, 3]],
        "tp": [[0, 1], [6, 7], [4, 5], [2, 3]],
    }
    parallel_state.init_model_parallel_group = _record
    try:
        with order_mod.pcp_topology_order(orders):
            parallel_state.init_model_parallel_group(
                [[0, 2, 4, 6], [1, 3, 5, 7]], 0, "gloo", group_name="pcp"
            )
            parallel_state.init_model_parallel_group(
                [[0, 1], [2, 3], [4, 5], [6, 7]], 0, "gloo", group_name="tp"
            )
            parallel_state.init_model_parallel_group([[0]], 0, "gloo", group_name="dp")
    finally:
        parallel_state.init_model_parallel_group = original

    assert seen["pcp"] == orders["pcp"]
    assert seen["tp"] == orders["tp"]
    assert seen["dp"] == [[0]]


def test_preserve_dcp_order_sorts_unsorted_and_disables_sort_ranks():
    """preserve_dcp_order=True sorts unsorted dcp ranks and passes sort_ranks=False
    to new_group, while leaving already-sorted or non-dcp axes with default
    sort_ranks=True.
    """
    import torch
    from vllm.distributed import parallel_state

    original_new_group = torch.distributed.new_group
    original_init = parallel_state.init_model_parallel_group

    calls = []
    seen_ranks = {}

    def _record_new_group(ranks=None, sort_ranks=True, **kwargs):
        calls.append(sort_ranks)
        return None

    def _fake_init(group_ranks, local_rank, backend, *args, **kwargs):
        axis = kwargs.get("group_name")
        seen_ranks[axis] = [list(g) for g in group_ranks]
        for ranks in group_ranks:
            torch.distributed.new_group(ranks)

    torch.distributed.new_group = _record_new_group
    parallel_state.init_model_parallel_group = _fake_init
    try:
        with order_mod.pcp_topology_order(None, preserve_dcp_order=True):
            patched = parallel_state.init_model_parallel_group

            # 1. Unsorted DCP group: sorted, and sort_ranks=False passed to new_group
            calls.clear()
            patched([[0, 8, 1, 9]], 0, "gloo", group_name="dcp")
            assert seen_ranks["dcp"] == [[0, 1, 8, 9]]
            assert calls == [False]

            # 2. Already-sorted DCP group: untouched, and default sort_ranks=True
            calls.clear()
            patched([[0, 1, 8, 9]], 0, "gloo", group_name="dcp")
            assert seen_ranks["dcp"] == [[0, 1, 8, 9]]
            assert calls == [True]

            # 3. Non-DCP axis: untouched, and default sort_ranks=True
            calls.clear()
            patched([[0, 2], [1, 3]], 0, "gloo", group_name="tp")
            assert seen_ranks["tp"] == [[0, 2], [1, 3]]
            assert calls == [True, True]

            calls.clear()
            patched([[0]], 0, "gloo", group_name="dp")
            assert seen_ranks["dp"] == [[0]]
            assert calls == [True]
    finally:
        torch.distributed.new_group = original_new_group
        parallel_state.init_model_parallel_group = original_init


def test_preserve_dcp_order_false_leaves_unsorted_dcp_untouched():
    """preserve_dcp_order=False leaves unsorted dcp group ranks untouched."""
    from vllm.distributed import parallel_state

    seen = {}
    before = parallel_state.init_model_parallel_group

    def _record(group_ranks, local_rank, backend, **kwargs):
        seen[kwargs.get("group_name")] = [list(g) for g in group_ranks]
        return None

    parallel_state.init_model_parallel_group = _record
    try:
        with order_mod.pcp_topology_order(None, preserve_dcp_order=False):
            parallel_state.init_model_parallel_group(
                [[0, 8, 1, 9]], 0, "gloo", group_name="dcp"
            )
    finally:
        parallel_state.init_model_parallel_group = before

    assert seen["dcp"] == [[0, 8, 1, 9]]
