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
"""TPU_MOE_ROUTING_COUNTS_DIR=<dir>: each MoE layer's routes per expert, the
input of a TPU_EXPERT_PLACEMENT table.

Every MoE layer of the target model that a table can place counts, on device,
the routes of this engine's real tokens to each of its experts (`count`,
called by `moe_routing.route`; padded rows are left out). After warm-up, the
first TP rank of each DP engine and pipeline stage adds the counts to host
totals and rewrites its own `<dir>/routing-counts-*.npz` at most once a minute
and at a clean shutdown: per layer, its table index and its routes to each
checkpoint expert, nothing else. Under a placement the router picks slots,
which the file maps back to checkpoint experts
(`expert_placement.expert_order`). `vllm_torchtpu.tools.build_expert_placement`
balances these files into a table.

Counting only reads the routing. Unset, no layer counts and the compiled
program is unchanged. The drafter's MoE layers are not counted: an EAGLE or
MTP draft forward does not mark its own padded rows.
"""

import os
import socket
import tempfile
import time

import numpy as np
import torch
from vllm.distributed.parallel_state import get_dp_group, get_pp_group, get_tp_group
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.model_loader.weight_utils import atomic_writer

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import expert_placement, token_padding
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tools.build_expert_placement import COUNTS_PREFIX, save_counts

logger = init_logger(__name__)

# The buffer a RoutedExperts layer holds its counts in: [experts] int32, entry
# s the routes to the expert in slot s; None on a layer that is not counted.
COUNTS_ATTR = "_tpu_routing_counts"
# The buffer holding the position of this rank's rows among those a counted
# layer is handed: its DP rank as a 1-element int64 tensor when vLLM hands it
# every DP rank's rows, None when it gets only this rank's.
DP_RANK_ATTR = "_tpu_routing_counts_dp_rank"
_WRITE_EVERY_S = 60

# Table layer index and layer of each counted MoE layer.
_counted: list[tuple[int, torch.nn.Module]] = []
# The counts file of this DP engine and pipeline stage, on its first TP rank.
_writer: "_Writer | None" = None


def declare(layer: torch.nn.Module) -> None:
    """Declare on a RoutedExperts layer the fields `count` reads, unset;
    `setup` turns them into buffers on the layers it counts."""
    setattr(layer, COUNTS_ATTR, None)
    setattr(layer, DP_RANK_ATTR, None)


def _set_buffer(layer: torch.nn.Module, name: str, value: torch.Tensor | None) -> None:
    # A buffer, so the in-place add of the compiled forward updates the
    # layer's state. register_buffer refuses a name the layer already holds.
    delattr(layer, name)
    layer.register_buffer(name, value, persistent=False)


def routing_counts(layer) -> torch.Tensor | None:
    """A counted layer's device counts [experts] (int32, entry s: the routes
    to slot s), or None for a layer that is not counted."""
    return getattr(layer, COUNTS_ATTR)


def setup(model: torch.nn.Module, device: torch.device) -> None:
    """Give each MoE layer of `model`, the target model, that a table can place
    its device counts; a no-op without TPU_MOE_ROUTING_COUNTS_DIR.

    Call after every MoE kernel is armed and before the first forward is
    traced: a compiled forward keeps the counting it was traced with. The
    platform rejects the settings counting cannot serve at all
    (`_validate_routing_counts_config`); this rejects a URI for the directory
    and the layers whose experts a fused kernel or the model itself picks.
    """
    global _writer
    _counted.clear()
    _writer = None
    counts_dir = envs.TPU_MOE_ROUTING_COUNTS_DIR
    if not counts_dir:
        return
    if "://" in counts_dir:
        raise ValueError(
            f"TPU_MOE_ROUTING_COUNTS_DIR={counts_dir} is a URI: the counts files "
            "are written to a local directory only. Set a local path and copy "
            "the files from it."
        )
    # Deferred: moe_runner imports the MoE methods, which import moe_routing,
    # which imports this module.
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        FUSED_ROUTING_KERNEL_SWITCHES,
        VllmMoERunner,
    )

    runners = [m for m in model.modules() if isinstance(m, VllmMoERunner)]
    # Only the runners' experts can count: the model picks the experts it
    # keeps without a runner itself, without `moe_routing.route`.
    held = {runner.routed_experts for runner in runners}
    without_runner = [
        module.layer_name
        for module in model.modules()
        if isinstance(module, RoutedExperts) and module not in held
    ]
    if without_runner:
        raise NotImplementedError(
            f"TPU_MOE_ROUTING_COUNTS_DIR cannot count MoE layers {without_runner}: "
            "the model picks their experts itself, without a MoE runner"
        )
    if not runners:
        logger.warning(
            "TPU_MOE_ROUTING_COUNTS_DIR=%s: no MoE layer here to count", counts_dir
        )
        return
    unplaceable = {
        runner.routed_experts.layer_name: reason
        for runner in runners
        if (reason := expert_placement.unplaceable_reason(runner)) is not None
    }
    runners = [r for r in runners if r.routed_experts.layer_name not in unplaceable]
    if not runners:
        raise ValueError(
            f"TPU_MOE_ROUTING_COUNTS_DIR={counts_dir}: no MoE layer of the model "
            f"can be placed ({unplaceable})"
        )
    if unplaceable:
        logger.warning(
            "TPU_MOE_ROUTING_COUNTS_DIR=%s does not count the MoE layers no "
            "placement can place: %s",
            counts_dir,
            unplaceable,
        )
    fused = [
        r.routed_experts.layer_name for r in runners if not r.picks_experts_in_route
    ]
    if fused:
        raise NotImplementedError(
            f"TPU_MOE_ROUTING_COUNTS_DIR cannot count MoE layers {fused}: a "
            f"fused kernel picks their experts. Unset {FUSED_ROUTING_KERNEL_SWITCHES}."
        )
    num_experts = {r.routed_experts.global_num_experts for r in runners}
    if len(num_experts) > 1:
        raise NotImplementedError(
            f"TPU_MOE_ROUTING_COUNTS_DIR: the MoE layers have {sorted(num_experts)} "
            "experts; a placement table holds one count"
        )
    for runner in runners:
        layer = runner.routed_experts
        counts = torch.zeros(layer.global_num_experts, dtype=torch.int32, device=device)
        _set_buffer(layer, COUNTS_ATTR, counts)
        dp_rank = None
        if runner.do_naive_dispatch_combine:
            # vLLM gathers every DP rank's rows over the DP group, so this
            # rank's sit at its position in the group, the dp_rank vLLM gives
            # the layer. Data, not a constant, so every rank compiles one
            # program.
            dp_rank = torch.tensor(
                [runner.moe_config.dp_rank], dtype=torch.int64, device=device
            )
        _set_buffer(layer, DP_RANK_ATTR, dp_rank)
        index = expert_placement.layer_index(layer.layer_name)
        assert index is not None  # unplaceable_reason admitted the layer
        _counted.append((index, layer))
    os.makedirs(counts_dir, exist_ok=True)
    # Fails here, before warm-up, when the directory cannot be written.
    with tempfile.TemporaryFile(dir=counts_dir):
        pass
    logger.info(
        "TPU_MOE_ROUTING_COUNTS_DIR=%s: counting the routes of %d MoE layers",
        counts_dir,
        len(_counted),
    )


def count(layer, topk_ids: torch.Tensor) -> None:
    """Add the routes of this engine's real tokens, among the rows of
    `topk_ids` [rows, topk] the layer was handed, to its counts; a no-op for a
    layer that is not counted. Runs inside the compiled forward."""
    counts = routing_counts(layer)
    if counts is None:
        return
    dp_rank = getattr(layer, DP_RANK_ATTR)
    if dp_rank is not None:
        # Every DP rank's rows, in DP group order and each padded to one
        # bucket: each DP rank counts only its own block.
        dp_size = layer.moe_config.dp_size
        topk = topk_ids.shape[-1]
        topk_ids = topk_ids.reshape(dp_size, -1, topk).index_select(0, dp_rank)[0]
    padding = token_padding.get_padding_mask_for_tokens(
        topk_ids.shape[0], is_local_tensor=True
    )
    assert padding is not None, "routing counts need the runner's padding mask"
    # A one-hot compare and a sum rather than a scatter-add.
    experts = torch.arange(counts.shape[0], device=counts.device, dtype=torch.int32)
    hit = (topk_ids[..., None] == experts) & ~padding[:, None, None]
    counts.add_(hit.sum(dim=(0, 1), dtype=torch.int32))


class _Writer:
    """Host totals of the counted layers' device counts, rewritten to one
    file."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.layers = [layer for _, layer in _counted]
        self.indices = np.array([index for index, _ in _counted], dtype=np.int64)
        # What was counted so far is the memory profile and warm-up.
        self.last = self.read()
        self.totals = np.zeros(self.last.shape, dtype=np.int64)
        # Entry [l, s]: the checkpoint expert in slot s of layer l.
        num_experts = self.last.shape[1]
        orders = [expert_placement.expert_order(layer) for layer in self.layers]
        self.order = np.array(
            [range(num_experts) if order is None else order for order in orders],
            dtype=np.int64,
        )
        self.due = self.next_due(time.time())
        # An empty file now, so an unwritable one fails at start.
        self.save()

    @staticmethod
    def next_due(now: float) -> float:
        # On whole minutes of the wall clock, so the engines of a DP group read
        # in the same step instead of each stalling the group in turn.
        return (now // _WRITE_EVERY_S + 1) * _WRITE_EVERY_S

    def read(self) -> np.ndarray:
        # Whole-buffer copies, which need no device program.
        counts = [getattr(layer, COUNTS_ATTR).cpu().numpy() for layer in self.layers]
        return np.stack(counts).view(np.uint32)

    def save(self) -> None:
        counts = np.zeros_like(self.totals)
        np.put_along_axis(counts, self.order, self.totals, axis=1)
        with atomic_writer(self.path, "wb") as f:
            save_counts(f, self.indices, counts)

    def step(self, final: bool) -> None:
        now = time.time()
        if now < self.due and not final:
            return
        self.due = self.next_due(now)
        counts = self.read()
        # uint32 differences stay exact across the int32 wrap of device counts.
        self.totals += (counts - self.last).astype(np.int64)
        self.last = counts
        try:
            self.save()
        except OSError as e:
            logger.warning("MoE routing counts not written to %s: %s", self.path, e)


def start_writing() -> None:
    """After warm-up: start this DP engine and pipeline stage's counts file,
    on its first TP rank. A no-op without counted layers."""
    global _writer
    # Every TP rank counts the same rows, so only the first writes them.
    if not _counted or not get_tp_group().is_first_rank:
        return
    # One writer per DP engine and pipeline stage; the host, process and start
    # time keep apart the servers that share the directory.
    name = (
        f"{COUNTS_PREFIX}dp{get_dp_group().rank_in_group}"
        f"-pp{get_pp_group().rank_in_group}-{socket.gethostname()}"
        f"-{os.getpid()}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.npz"
    )
    _writer = _Writer(os.path.join(envs.TPU_MOE_ROUTING_COUNTS_DIR, name))
    logger.info(
        "MoE routing counts of %d layers -> %s, rewritten at most every %d s",
        len(_counted),
        _writer.path,
        _WRITE_EVERY_S,
    )


def leave_out_counted() -> None:
    """Leave the routes counted since the last read out of the counts file:
    after the forwards that run between warm-up and serving (the pipeline chunk
    profile). A no-op on ranks without a counts file."""
    if _writer is not None:
        _writer.last = _writer.read()


def write(final: bool = False) -> None:
    """Before each step: add the device counts to the totals and rewrite the
    file, at most once a minute; at shutdown, with `final`, now. A no-op on
    ranks without a counts file."""
    if _writer is not None:
        _writer.step(final)
