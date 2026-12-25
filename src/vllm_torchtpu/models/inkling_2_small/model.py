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
"""Inkling2ForConditionalGeneration: thinkingmachines/Inkling-2-Small.

The Inkling-2-Mini decoder (``inkling2_mini/model.py``) as a plain stack:
each of the 48 layers is visited once (40 with a 1024-token window, 8
global), with no loop messages. Vision tower and MTP weights are skipped.
"""

from __future__ import annotations

from vllm_torchtpu.models.inkling2_mini.model import (
    Inkling2LoopForConditionalGeneration,
)
from vllm_torchtpu.models.inkling2_mini.ops.all_reduce import Inkling2AllReduce

from . import variants  # noqa: F401  (the supported variants)


class Inkling2ForConditionalGeneration(Inkling2LoopForConditionalGeneration):
    """Inkling2 text model; ``Inkling2TextConfig`` refuses a loop."""

    variant = "default"
    # At any TP width under EP the experts sit on TP / 2 groups of 2 ranks
    # (TP16: 8 groups), each rank holding half of every group expert's
    # intermediate (2304 // 2, whole 128-lane tiles): the same per-rank weight
    # bytes as flat EP, with the busiest group's work shared by two ranks.
    moe_expert_tp_size = 2
    # Each group also holds the last half of the previous group's experts, and
    # every step moves touched ones there to level the groups' work, so the
    # MoE all-reduce waits less for the busiest group. Costs half again the
    # expert weights in HBM (the KV pool shrinks by as much).
    moe_replicated_fraction = 0.5
    # The group half the ring away also holds each group's last expert, where
    # the rebalancer keeps the group's hottest: prefill steps level each such
    # pair with it before the ring flow, so a group's hottest expert can shed
    # work along two edges (0.76 GB a rank of the KV pool).
    moe_partner_replica = True
    # Mixed steps of the served 8192-token bucket keep the residual stream
    # sharded by token: the attention-residual mixes and output convs run on
    # T / TP rows, attention trades rows for heads by all-to-alls (with full
    # copies of its projections, ~10.2 GB a rank taken from the KV pool), and
    # the MoE's all-reduce becomes a reduce-scatter.
    sequence_parallel = True

    def get_model_all_reduce(self) -> Inkling2AllReduce:
        """`tpu_communicator.SupportsModelAllReduce`: the decode all-reduces
        on the direct Pallas all-reduce."""
        return Inkling2AllReduce()
