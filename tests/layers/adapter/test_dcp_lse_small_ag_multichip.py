# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""TPU_DCP_LSE_SMALL_AG's op over real collectives: the model-build hook and
the merge, eager and compiled.

On 8 ranks with every prerequisite flag on, each rank runs the real
`prebuild_lse_small_ag` (the `sharded_jax_op` registration, the shard_map and
partition specs, the rank and lane operands), twice (the second call must keep
the first op). Then, per (tokens, heads) case, it gathers its f32 lse with
`lse_small_ag`, eager and under torch.compile, and compares it bit for bit
with the group's all-gather; and it runs `cp_lse_ag_out_rs` with that gathered
lse and without it (its own all-gather), which must agree bit for bit. Two of
the cases are blocks that are not a multiple of the kernel's 1024-word tile
(the padded path). Positive control: a gathered lse with one element changed
must change the merge's output.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import test_cp_mla_merge_multichip as mm  # noqa: E402

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

WORLD_SIZE = 8
VDIM = 512
# (tokens, heads): 48 / 64 x 64 heads are aligned (3072 / 4096 words); 40 x 64
# (2560) and 48 x 32 (1536) take the padded path.
CASES = [(48, 64), (64, 64), (40, 64), (48, 32)]
FLAGS = {
    "TPU_DCP_LSE_SMALL_AG": True,
    "TPU_DCP_RANK_OPERAND": True,
    "TPU_DCP_INDEXER_SMALL_AG": True,
    "TPU_SC_TOPK_DCP_MERGE_FLAT": True,
}


def _lse(rank, tokens, heads):
    import numpy as np

    rng = np.random.default_rng(1000 * rank + 7 * tokens + heads)
    x = (rng.standard_normal((tokens, heads)) * 8).astype(np.float32)
    # Rows this rank owns no position of; every row stays finite on most ranks.
    x[rank % 5 :: 5] = -np.inf
    return x


def _check(rank, world, group, cp_mla, dcp_comm):
    import numpy as np
    import torch

    report = {}
    op = cp_mla._LSE_SMALL_AG_OPS.get(world)
    cp_mla.prebuild_lse_small_ag(world)
    report["idempotent"] = op is not None and cp_mla._LSE_SMALL_AG_OPS[world] is op
    gathered = mm._compile(lambda x: cp_mla.lse_small_ag(x, world))
    for tokens, heads in CASES:
        key = f"T{tokens}_H{heads}"
        try:
            lse = torch.from_numpy(_lse(rank, tokens, heads)).to("tpu")
            want = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0).cpu()
            eager = cp_mla.lse_small_ag(lse, world).cpu()
            comp = gathered(lse).cpu()

            def nd(a, want=want):
                return int((a.view(torch.int32) != want.view(torch.int32)).sum())

            c = {
                "elements": int(want.numel()),
                "eager_n_diff": nd(eager),
                "compiled_n_diff": nd(comp),
            }
            if heads % world == 0:
                rng = np.random.default_rng(50 + rank + tokens)
                out = torch.from_numpy(
                    rng.standard_normal((tokens, heads, VDIM)).astype(np.float32)
                ).to(torch.bfloat16)
                out = out.to("tpu")
                lses = eager.to("tpu")
                bad = eager.clone()
                peer = (rank + 1) % world
                row = (peer % 5 + 1) % 5  # a row the peer's lse has finite
                bad[peer, row, :] += 1.0
                ref = dcp_comm.cp_lse_ag_out_rs(out, lse, group).cpu()
                got = dcp_comm.cp_lse_ag_out_rs(out, lse, group, lses=lses).cpu()
                ctl = dcp_comm.cp_lse_ag_out_rs(
                    out, lse, group, lses=bad.to("tpu")
                ).cpu()
                c["merge_elements"] = int(ref.numel())
                c["merge_n_diff"] = int(
                    (got.view(torch.int16) != ref.view(torch.int16)).sum()
                )
                c["ctl_n_diff"] = int(
                    (ctl.view(torch.int16) != ref.view(torch.int16)).sum()
                )
            report[key] = c
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            traceback.print_exc()
            report[key] = {"error": repr(exc)[:600]}
    return report


def _run_worker(result_dir: Path) -> None:
    import torch
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    result: dict[str, object] = {"rank": rank}
    try:
        dist.init_process_group(backend="tpu_dist")
        torch.empty((1,), device="tpu").cpu()
        from vllm.distributed.parallel_state import (
            get_world_group,
            init_distributed_environment,
            init_model_parallel_group,
        )

        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=int(os.environ["LOCAL_RANK"]),
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        from vllm_torchtpu.distributed import dcp as dcp_mod
        from vllm_torchtpu.distributed import dcp_comm
        from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla

        wg = get_world_group()
        group = init_model_parallel_group(
            [list(range(world))],
            wg.local_rank,
            dist.get_backend(wg.device_group),
            group_name="t5d_lse_small_ag",
        )
        cp_mla.get_dcp_group = lambda: group
        dcp_mod.get_dcp_group = lambda: group
        for k, v in FLAGS.items():
            setattr(cp_mla.envs, k, v)
        cp_mla.prebuild_lse_small_ag(world)  # the real model-build hook
        result["check"] = _check(rank, world, group, cp_mla, dcp_comm)
    except BaseException as exc:  # noqa: BLE001
        traceback.print_exc()
        result["error"] = repr(exc)
    finally:
        (result_dir / f"rank_{rank}.json").write_text(json.dumps(result, indent=1))
    if "error" in result:
        raise SystemExit(1)


def test_lse_small_ag_builds_and_matches_the_all_gather_on_real_collectives(
    tmp_path,
):
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={WORLD_SIZE}",
        str(Path(__file__).resolve()),
        "--result-dir",
        str(tmp_path),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=Path(__file__).resolve().parents[3],
        env=mm._prepare_worker_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=mm.LAUNCH_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        output = f"timed out\n{exc.output or ''}"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=60)
    results = mm._results(tmp_path, WORLD_SIZE)
    assert not [r for r in results if "error" in r], (results, output[-8000:])
    for r in results:
        check = r["check"]
        assert check["idempotent"], (r["rank"], "prebuild replaced its op")
        for tokens, heads in CASES:
            key = f"T{tokens}_H{heads}"
            c = check[key]
            print(f"LSESMALLAG rank {r['rank']} {key}: {c}")
            assert "error" not in c, (r["rank"], key, c)
            assert c["eager_n_diff"] == 0, ("eager gather not bitwise", key, c)
            assert c["compiled_n_diff"] == 0, ("compiled gather not bitwise", key, c)
            if "merge_n_diff" in c:
                assert c["merge_n_diff"] == 0, ("merge not bitwise", key, c)
                assert c["ctl_n_diff"] > 0, ("merge control not caught", key, c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--result-dir", type=Path, required=True)
    a = p.parse_args()
    _run_worker(a.result_dir)
