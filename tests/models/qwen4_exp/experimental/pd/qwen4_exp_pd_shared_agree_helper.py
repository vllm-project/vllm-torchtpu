# SPDX-License-Identifier: Apache-2.0
"""Subprocess helper for test_qwen4_exp_pd_shared_wiring agreement test."""

import json
import os
import sys

import torch
import torch.distributed as dist

from vllm_torchtpu.models.qwen4_exp.experimental import pd_connector as pc


class _CollectiveStaging:
    shared = object()

    def __init__(self, group):
        self.group = group
        self.events: list[tuple[str, int]] = []

    def plan_repack(self, uuid, tables, num_tokens):
        self.events.append(("plan", uuid))
        return uuid

    def run_repack(self, plan):
        # Stand in for the device all-gather: a disagreement would hang here.
        token = torch.tensor([plan], dtype=torch.int32)
        dist.all_reduce(token, op=dist.ReduceOp.SUM, group=self.group)
        self.events.append(("run", plan))

    def release(self, uuid):
        self.events.append(("release", uuid))


def main() -> None:
    rank, world, port, missing = (int(a) for a in sys.argv[1:5])
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        group = dist.new_group(list(range(world)), backend="gloo")
        w = object.__new__(pc.Qwen4ExpRaidenWorker)
        w.tp_rank = rank
        w._sync_on = lambda: True
        w._tp_cpu_group = lambda: group
        w._staging = _CollectiveStaging(group)
        w._pending_repacks = {
            "a": (1, [[1]], 4096),
            "b": (2, [[2]], 4096),
            "c": (3, [[3]], 4096),
        }
        if rank == missing:
            del w._pending_repacks["b"]
        w.repack_landed(["a", "b", "c"], drop=())
        print(
            json.dumps(
                {
                    "rank": rank,
                    "events": w._staging.events,
                    "left": sorted(w._pending_repacks),
                }
            ),
            flush=True,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
