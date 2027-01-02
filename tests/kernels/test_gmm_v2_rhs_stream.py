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
"""The grouped matmul's rhs stream (whole-expert rhs slabs through
emit_pipeline's look-ahead buffers, the first slab's copy started by hand) is
off unless the caller passes gmm_v2's rhs_stream, and then covers only
whole-expert tiles of non-fused projections with more than one weight group
and without bias or packed weights."""

import inspect
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.megablox import gmm_v2

pytestmark = pytest.mark.cpu_test


def _cfgs(
    fuse_act=None,
    tile_n=1024,
    tile_k=4096,
    has_bias=False,
    unpack=False,
    rhs_stream=True,
    groups=8,
    global_scale=False,
    compact_scale=False,
):
    """The fields use_rhs_stream reads: a GMM2 of 4096 x 1024 per expert."""
    return SimpleNamespace(
        rhs_stream=rhs_stream,
        fuse_act=fuse_act,
        out_size_n=1024,
        tiles=SimpleNamespace(tile_n=tile_n, tile_k=tile_k),
        dims=SimpleNamespace(size_k=4096, size_group=groups),
        rhs_cfgs=SimpleNamespace(
            has_bias=has_bias,
            should_unpack=unpack,
            has_global_scale=global_scale,
            has_compact_scale=compact_scale,
        ),
    )


def test_the_default_is_emit_pipelines_rhs_path():
    assert inspect.signature(gmm_v2.gmm_v2).parameters["rhs_stream"].default is False
    assert gmm_v2.GmmConfigs.__dataclass_fields__["rhs_stream"].default is False


def test_off_whole_expert_tiles_keep_emit_pipeline():
    assert gmm_v2.use_rhs_stream(_cfgs(rhs_stream=False)) is False


@pytest.mark.parametrize(
    "cfgs,streamed",
    [
        (_cfgs(), True),
        (_cfgs(fuse_act="silu"), False),
        (_cfgs(tile_n=512), False),
        (_cfgs(tile_k=2048), False),
        (_cfgs(has_bias=True), False),
        (_cfgs(unpack=True), False),
        # One weight group, as the linear layers pass: one slab, nothing to
        # fetch ahead.
        (_cfgs(groups=1), False),
        (_cfgs(groups=2), True),
        # The slots hold FP32 scales, and the streamed run rebuilds the rhs
        # buffers without a global scale.
        (_cfgs(global_scale=True), False),
        (_cfgs(compact_scale=True), False),
    ],
    ids=[
        "whole_expert",
        "fused",
        "split_n",
        "split_k",
        "bias",
        "packed",
        "one_group",
        "two_groups",
        "global_scale",
        "compact_scale",
    ],
)
def test_on_only_whole_expert_tiles_stream(cfgs, streamed):
    assert bool(gmm_v2.use_rhs_stream(cfgs)) is streamed


# group_sizes past the 8 the kernel is given hold garbage, as the scalar
# memory past the array would; local groups 0..3 are lhs groups 4..7.
_SIZES_AND_GARBAGE = [5, 7, 9, 12, 0, 0, 0, 0, 3, 3, 3, 3]


@pytest.mark.parametrize(
    "lhs_groups, offset, sizes, first, bound",
    [
        # No local group has rows: nothing is streamed. The search's last check
        # also reads index 8 (jnp.logical_and evaluates both sides) and drops
        # it; the garbage there shows that value cannot decide the result.
        (8, 4, _SIZES_AND_GARBAGE, 4, 4),
        (8, 4, [5, 7, 9, 12, 0, 6, 0, 0], 1, 4),
        # A copy-slot rhs at offset 0: the bound is the lhs groups.
        (8, 0, [0, 0, 4, 0, 0, 0, 0, 0], 2, 8),
        (8, 0, [0] * 8 + [3], 8, 8),
        # More lhs groups past the offset (12) than rhs groups (8), as in a
        # sharded call: the bound is the rhs groups. No local group has rows,
        # and lhs group 12, the first non-empty one, is past them, so nothing
        # is streamed (a first group of 8 would copy rhs group 8, past the 8
        # the kernel holds).
        (16, 4, [5, 7, 9, 12] + [0] * 8 + [3, 0, 0, 0], 8, 8),
    ],
)
def test_the_first_streamed_group_stays_inside_the_lhs_groups(
    lhs_groups, offset, sizes, first, bound
):
    """The stream starts its first slab only for a local group below
    fill_metadata's bound, the fewer of the rhs groups and the lhs groups past
    the offset: a copy-slot rhs (more weight slots than lhs groups) never
    streams a slab for rows past the array, and a sharded call (more lhs
    groups past the offset than rhs groups) never streams a slab past the rhs
    groups it holds."""
    dims = SimpleNamespace(size_group=8, size_lhs_group=lhs_groups)
    cfgs = SimpleNamespace(dims=dims)
    got_first, got_bound = gmm_v2.first_stream_group(
        jnp.asarray(sizes, jnp.int32), jnp.int32(offset), cfgs
    )
    assert (int(got_first), int(got_bound)) == (first, bound)
