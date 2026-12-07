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
# ruff: noqa: E501
"""Device bench of the GLM DCP fold's remote-DMA push (raiden/glm_dcp_fold_push.py).

Runs in the engine's process layout: one process a TensorCore, 16 processes over
the two hosts of a tpu7x 2x2x2 slice, torch.distributed on ``tpu_dist``, the
(dcp_lane, dcp) mesh of a TP16 DCP4 decode (4 lanes x 4 shards).

1. CHECK: small pools of the nope u32[256,128], packed rope u32[32,128] and SAL
   indexer u8[33,4,256] forms on all 16 ranks, landed as the lane wire lands
   two loads (glm_dcp_fold.plan_fold_load): one with no prefix, whose every
   group lands in its first target page (the landed slot in the block the fold
   writes first), and one whose 6-page prefix ends inside a group (a head
   group landing in a scratch block, its first target pages live prefix
   content). The served program folds them from a step table, and every block
   of every rank is compared with the numpy fold of the four slots: target
   pages by category (in-place group, head group, other), prefix pages and
   every other block unchanged.
2. TIME: the device time of one program over GLM-5.2's 180 pools (79 nope, 79
   rope, --indexer-layers SAL) at --blocks blocks, whole groups landing in their
   first target page, at each of --groups; enqueue to event less host
   dispatch, median of --reps on quiescent pools, all 16 ranks at once; pool
   storage pointers before and after.
3. HLO: rank 0's optimized HLO of every fold module (--dump-ranks): aliased
   parameters, pool-sized copies, preallocated temp; the line
   ``POOL_COPIES read=<n> expected=0`` over the push modules.

Arms: push (the served program: chained ops, barrier, nope by the XLA transpose,
rope by row moves and a lane roll, SAL by the MXU), push_ropexla (rope by the
XLA transpose), push_xla (rope and SAL by the XLA transpose), push_nobar (no
barrier), push_unchained (pools not chained), push_c2 and push_c4 (a page as 2
or 4 DMAs where its rows divide), push_direct (a diagnostic, not served: the
exchange kernel reads the landed slots from the pool itself, so the pool is an
operand of the communicating kernel), ag (glm_dcp_fold_lanes' all-gather
program, today's lane fold). The HLO lines and POOL_COPIES are given per arm.

  python3 glm_dcp_fold_push_bench.py launch --node-rank N --nnodes 2 --head HOST -- [worker args]

prints CHECK, TIME, HLO and POOL_COPIES lines on rank 0 and writes cells.jsonl
under --out-dir.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time

import numpy as np

PAGE, INTERLEAVE, FOLD = 256, 4, 4
BLOCK_TOKENS = PAGE * 4
FORMS = {
    "nope": ((256, 128), "uint32", "token_major"),
    "rope": ((32, 128), "uint32", "token_major"),
    "idx": ((33, 4, 256), "uint8", "token_minor"),
}
ARMS = (
    "push",
    "push_ropexla",
    "push_xla",
    "push_nobar",
    "push_unchained",
    "push_c2",
    "push_c4",
    "push_direct",
    "ag",
)


# ---------------------------------------------------------------------------
# Launcher: one per host, spawns the host's ranks (glm_dcp_fold_lane_bench's).
# ---------------------------------------------------------------------------


def _my_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return socket.gethostbyname(socket.gethostname())
    finally:
        s.close()


def _rendezvous(node_rank: int, nnodes: int, head: str, port: int):
    """Every host's IP and one xprof session id, through a TCPStore on host 0."""
    from datetime import timedelta

    import torch.distributed as dist

    store = dist.TCPStore(
        host_name=head,
        port=port,
        world_size=nnodes,
        is_master=node_rank == 0,
        timeout=timedelta(seconds=1800),
    )
    store.set(f"ip_{node_rank}", _my_ip())
    if node_rank == 0:
        store.set("xprof", str(time.time_ns()))
    keys = [f"ip_{i}" for i in range(nnodes)]
    store.wait(keys + ["xprof"], timedelta(seconds=1800))
    ips = [store.get(k).decode() for k in keys]
    return store, ips, store.get("xprof").decode()


def launch(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nnodes", type=int, default=2)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--head", required=True)
    p.add_argument("--rdzv-port", type=int, default=29611)
    p.add_argument("--master-port", type=int, default=29612)
    p.add_argument("--sb-base-port", type=int, default=8070)
    p.add_argument("--topology", default="")
    args, worker_args = p.parse_known_args(argv)
    if worker_args and worker_args[0] == "--":
        worker_args = worker_args[1:]
    head_ip = _my_ip() if args.node_rank == 0 else None
    for _ in range(1800):
        if head_ip:
            break
        try:
            head_ip = socket.gethostbyname(args.head)
        except OSError:
            time.sleep(1)
    if not head_ip:
        raise RuntimeError(f"{args.head} did not resolve in 30 min")
    store, ips, xprof = _rendezvous(
        args.node_rank, args.nnodes, head_ip, args.rdzv_port
    )
    world = args.nnodes * args.procs
    sb = ",".join(
        f"{ip}:{args.sb_base_port + i}" for ip in ips for i in range(args.procs)
    )
    topology = (args.topology or os.environ.get("TORCH_TPU_TOPOLOGY", "")).replace(
        "x", ","
    ) or "2,2,2,2"
    print(
        f"LAUNCH node={args.node_rank} ips={ips} sb={sb} topology={topology}",
        flush=True,
    )
    procs = []
    for local in range(args.procs):
        rank = args.node_rank * args.procs + local
        env = dict(os.environ)
        for name in (
            "TPU_VISIBLE_CHIPS",
            "TPU_VISIBLE_DEVICES",
            "TPU_PROCESS_ADDRESSES",
        ):
            env.pop(name, None)
        cache = f"/tmp/foldpush-cache/rank{rank}"
        env.update(
            RANK=str(rank),
            LOCAL_RANK=str(local),
            LOCAL_WORLD_SIZE=str(args.procs),
            WORLD_SIZE=str(world),
            NNODES=str(args.nnodes),
            NODE_RANK=str(args.node_rank),
            TPU_NUM_HOSTS=str(args.nnodes),
            MASTER_ADDR=ips[0],
            MASTER_PORT=str(args.master_port),
            TORCH_TPU_SLICEBUILDER_ADDRESSES=sb,
            TORCH_TPU_TOPOLOGY=topology,
            TORCH_TPU_XPROF_SESSION_ID=xprof,
            # A cold compile on every rank: no rank reads another's programs.
            TORCH_TPU_CACHE_DIR=cache,
            TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE=cache,
            TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=cache + "/t3",
            TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT=cache + "/t3",
            TORCHINDUCTOR_CACHE_DIR=cache + "/inductor",
            PYTHONUNBUFFERED="1",
        )
        procs.append(
            subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "worker", *worker_args],
                env=env,
            )
        )
    rc = 0
    for proc in procs:
        rc = rc or proc.wait()
    print(f"LAUNCH node={args.node_rank} exit={rc}", flush=True)
    del store
    return rc


# ---------------------------------------------------------------------------
# Worker.
# ---------------------------------------------------------------------------


def _worker_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default="1,4,16")
    p.add_argument("--arms", default="push,push_xla,ag")
    p.add_argument("--check-arms", default="push,push_xla")
    p.add_argument("--blocks", type=int, default=3308)
    p.add_argument("--layers", type=int, default=79)
    p.add_argument("--indexer-layers", type=int, default=22)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--xprof-cells", default="push:16")
    p.add_argument("--xprof-ranks", default="0")
    p.add_argument("--dump-ranks", default="0")
    p.add_argument("--dump-dir", default="/tmp/xla-dump")
    p.add_argument(
        "--out-dir",
        default=os.path.join(os.environ.get("CDK_OUTPUT_DIR", "/tmp"), "foldpush"),
    )
    p.add_argument("--skip-check", action="store_true")
    p.add_argument("--timeout-s", type=int, default=5400)
    return p.parse_args(argv)


class Ctx:
    def __init__(self, args):
        self.args = args
        self.rank = int(os.environ["RANK"])
        self.world = int(os.environ["WORLD_SIZE"])

    def log(self, kind: str, rec: dict) -> None:
        if self.rank != 0:
            return
        print(f"{kind} {json.dumps(rec, sort_keys=True, default=str)}", flush=True)
        os.makedirs(self.args.out_dir, exist_ok=True)
        with open(os.path.join(self.args.out_dir, "cells.jsonl"), "a") as f:
            f.write(
                json.dumps({"kind": kind, **rec}, sort_keys=True, default=str) + "\n"
            )


def gather(ctx, value):
    out = [None] * ctx.world
    ctx.dist.all_gather_object(out, value, group=ctx.gloo)
    return out


def barrier(ctx):
    ctx.dist.barrier(group=ctx.gloo)


def sync(tensors, wait=True):
    from vllm_torchtpu.utils import synchronize_tensors

    synchronize_tensors(list(tensors), wait=wait)


def storage_ptr(t):
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    return rpm._storage_ptr(t)


def ints(ctx, values):
    return ctx.torch.from_numpy(np.ascontiguousarray(values, dtype=np.int32)).to(
        ctx.device
    )


def _tdtype(torch, name):
    return {"uint32": torch.uint32, "uint8": torch.uint8}[name]


def mesh(ctx):
    if getattr(ctx, "mesh", None) is None:
        from torch_tpu._internal.pallas import get_pallas_mesh

        ctx.mesh = get_pallas_mesh(
            axis_names=(ctx.gl.LANE_AXIS, ctx.gl.DCP_AXIS),
            mesh_shape=(FOLD, ctx.world // FOLD),
        )
    return ctx.mesh


def program_for(ctx, arm, forms):
    """The step program of ``arm`` over pools of these forms, called as
    ``program(pools, table, row, iota)``."""
    gf, gl, gp = ctx.gf, ctx.gl, ctx.gp
    geom = gf.FoldGeometry(fold=FOLD, page_tokens=PAGE, interleave=INTERLEAVE)
    if arm == "ag":
        return gl.lane_fold_step_program(forms, geom, mesh(ctx))
    if arm == "push_direct":
        return direct_program(ctx, forms, geom)
    placement = {
        "push_ropexla": {gf.TOKEN_MAJOR: "xla"},
        "push_xla": {gf.TOKEN_MAJOR: "xla", gf.TOKEN_MINOR: "xla"},
    }.get(arm)
    return gp.push_fold_step_program(
        forms,
        geom,
        mesh(ctx),
        ctx.rank,
        ctx.device,
        placement=placement,
        chained=arm != "push_unchained",
        barrier=arm != "push_nobar",
        chunks={"push_c2": 2, "push_c4": 4}.get(arm, 1),
    )


def _direct_kernel(
    num_ref,
    coords_ref,
    land_ref,
    pool_ref,
    recv_ref,
    send_sem,
    recv_sem,
    copy_sem,
    *,
    lanes,
    dcp_size,
):
    """glm_dcp_fold_push._push_kernel reading each landed slot from the pool."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    num = num_ref[0]
    lane, dcp = coords_ref[0], coords_ref[1]

    def peer(step):
        return {
            "device_id": lax.rem(lane + step, lanes) * dcp_size + dcp,
            "device_id_type": pl.DeviceIdType.LOGICAL,
        }

    def src(g):
        return pool_ref.at[pl.ds(land_ref[g], 1)]

    def dst(g):
        return recv_ref.at[pl.ds(g * lanes + lane, 1)]

    @pl.when(num > 0)
    def _exchange():
        sem = pltpu.get_barrier_semaphore()
        for step in range(1, lanes):
            pl.semaphore_signal(sem, 1, **peer(step))
        pl.semaphore_wait(sem, lanes - 1)

        @pl.loop(0, num)
        def _start(g):
            pltpu.make_async_copy(src(g), dst(g), copy_sem).start()
            for step in range(1, lanes):
                pltpu.make_async_remote_copy(
                    src_ref=src(g),
                    dst_ref=dst(g),
                    send_sem=send_sem,
                    recv_sem=recv_sem,
                    **peer(step),
                ).start()

        @pl.loop(0, num)
        def _wait(g):
            pltpu.make_async_copy(src(g), dst(g), copy_sem).wait()
            for step in range(1, lanes):
                copy = pltpu.make_async_remote_copy(
                    src_ref=src(g),
                    dst_ref=dst(g),
                    send_sem=send_sem,
                    recv_sem=recv_sem,
                    **peer(step),
                )
                copy.wait_send()
                copy.wait_recv()


_DIRECT: dict = {}
_DIRECT_OPS: dict = {}


def direct_program(ctx, forms, geom):
    """The push program with no copy-out: one op a pool, chained, the pool an
    operand of the exchange kernel and then donated to the scatter."""
    key = tuple(forms)
    if key in _DIRECT:
        return _DIRECT[key]
    import functools
    import inspect

    import jax
    import torch
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    gf, gl, gp = ctx.gf, ctx.gl, ctx.gp
    m = mesh(ctx)
    dcp_size = ctx.world // FOLD
    spec = P(gl.LANE_AXIS)
    in_specs = (spec,) * (1 + len(gp.PUSH_OPERANDS))

    def make_op(form):
        # One registered op a form name: programs over other pool lists reuse it.
        if form in _DIRECT_OPS:
            return _DIRECT_OPS[form]
        placement = gp.default_placement(form, geom)

        def body(pool, num_land, land, iota, num_writes, src, dst, coords):
            del iota
            kernel = functools.partial(_direct_kernel, lanes=FOLD, dcp_size=dcp_size)
            recv = pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct(
                    (land.shape[0] * FOLD, *pool.shape[1:]), pool.dtype
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                    out_specs=pl.BlockSpec(memory_space=pl.ANY),
                    scratch_shapes=[pltpu.SemaphoreType.DMA] * 3,
                ),
                compiler_params=pltpu.CompilerParams(collective_id=0),
                name="glm_dcp_fold_push_direct",
            )(num_land, coords, land, pool)
            if placement == "mxu":
                folded = gp.fold_token_minor_mxu(recv, geom)
            elif placement == "rows":
                folded = gp.fold_two_runs_a_row(recv, geom)
            else:
                folded = gf.fold_pages_jax(recv, form.kind, geom)
            new_pool = gf.scatter_rows_into(folded, pool, num_writes, src, dst)
            return jax.lax.optimization_barrier((new_pool, num_land))

        def fn(*args):
            return tuple(
                jax.shard_map(
                    body,
                    mesh=m,
                    in_specs=in_specs,
                    out_specs=(spec, spec),
                    check_vma=False,
                )(*args)
            )

        fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
            [
                inspect.Parameter(
                    n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
                )
                for n in ("pool", *gp.PUSH_OPERANDS)
            ],
            return_annotation=tuple[jax.Array, jax.Array],
        )

        def fake(pool, num_land, *rest):
            del rest
            return torch.empty_like(pool), torch.empty_like(num_land)

        shape = "x".join(map(str, form.page_shape))
        _DIRECT_OPS[form] = sharded_jax_op(
            f"pallas::glm_dcp_fold_push_direct_{form.kind}_{shape}_{form.dtype}",
            fn,
            mesh=m,
            input_partition_specs=in_specs,
            output_partition_specs=(spec, spec),
            donate_argnums=(0,),
            fake=fake,
        )
        return _DIRECT_OPS[form]

    ops = [make_op(form) for form in forms]
    gf._raise_recompile_limit()

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run(pools, table, row, iota, coords):
        num_land, *rest = gl.select_lane_fold_operands(table, row, iota, FOLD)
        marker = num_land
        for pool, op in zip(pools, ops):
            new_pool, marker = op(pool, marker, *rest, coords)
            pool.copy_(new_pool)
        return marker

    _DIRECT[key] = gp.PushFoldProgram(
        run=run, coords=gp.push_coords(ctx.rank, dcp_size, ctx.device)
    )
    return _DIRECT[key]


def run_batch(ctx, program, pools, batch):
    gf, gl = ctx.gf, ctx.gl
    consts = gl.lane_fold_constants(ctx.device)
    table = gf.upload_fold_table(FOLD, [batch], ctx.device)
    return program(list(pools), table, consts.rows[0], consts.iota[batch.groups])


# ---------------------------------------------------------------------------
# CHECK: the byte check against the numpy fold.
# ---------------------------------------------------------------------------


def check_plans(gf):
    """Two lane-wire loads: A (9 pages, no prefix), B (13 pages, a 6-page prefix:
    a head group in scratch). Returns the groups, the pool's blocks, the prefix
    blocks and each target block's category."""
    table_a, table_b, scratch = list(range(2, 11)), list(range(12, 25)), 30
    a = gf.plan_fold_load(
        fold=FOLD,
        num_tokens=8 * BLOCK_TOKENS + 5,
        dst_page_tokens=BLOCK_TOKENS,
        request_block_ids=table_a,
        prefix_pages=0,
        scratch_block_ids=[],
        lane_wire=True,
    )
    b = gf.plan_fold_load(
        fold=FOLD,
        num_tokens=12 * BLOCK_TOKENS + 7,
        dst_page_tokens=BLOCK_TOKENS,
        request_block_ids=table_b,
        prefix_pages=6,
        scratch_block_ids=[scratch],
        lane_wire=True,
    )
    groups = [*a.groups, *b.groups]
    category = {}
    for group in groups:
        head = group.out[0] == gf.NO_TARGET
        for block in group.out:
            if block == gf.NO_TARGET:
                continue
            category[block] = (
                "head" if head else ("in_place" if block == group.land[0] else "other")
            )
    return groups, scratch + 2, set(table_b[:6]), category


def _page(seed, shape, dtype):
    raw = np.random.default_rng(seed).integers(
        0, int(np.iinfo(dtype).max) + 1, shape, dtype=np.uint64
    )
    return raw.astype(dtype)


def run_check(ctx, arm):
    torch, gf, gl = ctx.torch, ctx.gf, ctx.gl
    geom = gf.FoldGeometry(fold=FOLD, page_tokens=PAGE, interleave=INTERLEAVE)
    groups, blocks, prefix, category = check_plans(gf)
    dcp_size = ctx.world // FOLD
    lane, d = divmod(ctx.rank, dcp_size)
    pools, forms, wants = [], [], []
    for index, (name, (shape, dtype_name, kind)) in enumerate(FORMS.items()):
        dtype = np.dtype(dtype_name)
        pool = np.stack(
            [_page((1, ctx.rank, index, b), shape, dtype) for b in range(blocks)]
        )
        slots = [
            [_page((2, d, index, i, q), shape, dtype) for q in range(FOLD)]
            for i in range(len(groups))
        ]
        for i, group in enumerate(groups):
            pool[group.land[0]] = slots[i][lane]
        want = pool.copy()
        for i, group in enumerate(groups):
            folded = gf.fold_pages_reference(np.stack(slots[i]), kind, geom)
            for h, block in enumerate(group.out):
                if block != gf.NO_TARGET:
                    want[block] = folded[h]
        t = torch.from_numpy(pool).to(ctx.device)
        pools.append(t)
        forms.append(gf.PoolForm.of(t, kind))
        wants.append(want)
    sync(pools)
    ptrs = [storage_ptr(p) for p in pools]
    batch = gl.build_lane_fold_batch(FOLD, groups, 16)
    barrier(ctx)
    t0 = time.perf_counter()
    marker = run_batch(ctx, program_for(ctx, arm, forms), pools, batch)
    sync([marker])
    first_s = time.perf_counter() - t0
    mine = {}
    for (name, _), pool, want in zip(FORMS.items(), pools, wants):
        got = pool.cpu().numpy()
        rec = {}
        for block in range(blocks):
            cat = category.get(block) or ("prefix" if block in prefix else "untouched")
            n, bad = rec.get(cat, (0, 0))
            rec[cat] = (n + 1, bad + int(not np.array_equal(got[block], want[block])))
        mine[name] = rec
    moved = sum(1 for p, ptr in zip(pools, ptrs) if storage_ptr(p) != ptr)
    allr = gather(ctx, {"forms": mine, "moved": moved, "first_s": first_s})
    table = {}
    for r in allr:
        for name, rec in r["forms"].items():
            for cat, (n, bad) in rec.items():
                tn, tb = table.get((name, cat), (0, 0))
                table[(name, cat)] = (tn + n, tb + bad)
    rec = {
        "arm": arm,
        "ok": all(bad == 0 for _, bad in table.values())
        and not any(r["moved"] for r in allr),
        "blocks_bad_by_form_and_case": {
            f"{name}/{cat}": {"blocks": n, "bad": bad}
            for (name, cat), (n, bad) in sorted(table.items())
        },
        "ranks_moved": [i for i, r in enumerate(allr) if r["moved"]],
        "first_call_s_max": round(max(r["first_s"] for r in allr), 2),
        "groups": len(groups),
    }
    ctx.log("CHECK", rec)
    del pools
    return rec["ok"]


# ---------------------------------------------------------------------------
# TIME: one program over the 180 pools.
# ---------------------------------------------------------------------------


def build_pools(ctx):
    torch, gf = ctx.torch, ctx.gf
    pools, forms = [], []
    for name, count in (
        ("nope", ctx.args.layers),
        ("rope", ctx.args.layers),
        ("idx", ctx.args.indexer_layers),
    ):
        shape, dtype, kind = FORMS[name]
        for _ in range(count):
            pool = torch.zeros(
                (ctx.args.blocks, *shape),
                dtype=_tdtype(torch, dtype),
                device=ctx.device,
            )
            pools.append(pool)
            forms.append(gf.PoolForm.of(pool, kind))
    sync(pools)
    return pools, forms


def whole_groups(gf, first, count):
    return [
        gf.FoldGroup(
            land=(first + FOLD * i, *(gf.NO_TARGET,) * (FOLD - 1)),
            out=tuple(range(first + FOLD * i, first + FOLD * (i + 1))),
        )
        for i in range(count)
    ]


def _profiler(ctx, cell):
    import torch.profiler
    from torch_tpu._internal.profiler import TpuProfilerConfig

    out = os.path.join(
        ctx.args.out_dir, "xprof", f"rank{ctx.rank}_{cell.replace(':', '_g')}"
    )
    os.makedirs(out, exist_ok=True)
    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.PrivateUse1,
        ],
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            dir_name=out, use_gzip=True
        ),
        experimental_config=TpuProfilerConfig(
            run_dir=out,
            experimental_options={
                "tpu_trace_mode": "TRACE_COMPUTE",
                "tpu_num_sparse_cores_to_trace": 1,
                "tpu_num_sparse_core_tiles_to_trace": 1,
            },
        ),
    ), out


def run_time(ctx, arm, groups_n, pools, forms):
    torch, gf, gl = ctx.torch, ctx.gf, ctx.gl
    a = ctx.args
    program = program_for(ctx, arm, forms)
    batch = gl.build_lane_fold_batch(
        FOLD, whole_groups(gf, 64, groups_n), gf.fold_group_bucket(groups_n)
    )
    consts = gl.lane_fold_constants(ctx.device)
    table = gf.upload_fold_table(FOLD, [batch], ctx.device)

    def call():
        return program(list(pools), table, consts.rows[0], consts.iota[batch.groups])

    ptrs = [storage_ptr(p) for p in pools]
    barrier(ctx)
    sync(pools)
    t0 = time.perf_counter()
    sync([call()])
    compile_s = time.perf_counter() - t0
    cell = f"{arm}:{groups_n}"
    xprof_cells = {c.strip() for c in a.xprof_cells.split(",") if c.strip()}
    xprof_ranks = {int(r) for r in a.xprof_ranks.split(",") if r.strip()}
    prof = out = None
    if cell in xprof_cells and ctx.rank in xprof_ranks:
        prof, out = _profiler(ctx, cell)
        prof.__enter__()
    dispatch, e2d = [], []
    try:
        for _ in range(a.reps):
            barrier(ctx)
            sync(pools)
            t0 = time.perf_counter()
            marker = call()
            t1 = time.perf_counter()
            event = torch.tpu.Event()
            event.record()
            event.synchronize()
            done = time.perf_counter()
            sync([marker])
            dispatch.append((t1 - t0) * 1e3)
            e2d.append((done - t0) * 1e3)
    finally:
        if prof is not None:
            prof.__exit__(None, None, None)
            print(f"XPROF rank{ctx.rank} {cell} -> {out}", flush=True)
    moved = sum(1 for p, ptr in zip(pools, ptrs) if storage_ptr(p) != ptr)
    mine = {
        "device_ms": float(np.median(e2d)) - float(np.median(dispatch)),
        "dispatch_ms": float(np.median(dispatch)),
        "compile_s": compile_s,
        "moved": moved,
    }
    allr = gather(ctx, mine)
    dev = [r["device_ms"] for r in allr]
    page_bytes = {"nope": 256 * 128 * 4, "rope": 32 * 128 * 4, "idx": 33 * 4 * 256}
    rank_page = (
        a.layers * (page_bytes["nope"] + page_bytes["rope"])
        + a.indexer_layers * page_bytes["idx"]
    )
    rec = {
        "arm": arm,
        "groups": groups_n,
        "bucket": batch.groups,
        "pools": len(pools),
        "device_ms_med": round(float(np.median(dev)), 3),
        "device_ms_max": round(max(dev), 3),
        "device_ms_by_rank": [round(x, 3) for x in dev],
        "dispatch_ms_med": round(float(np.median([r["dispatch_ms"] for r in allr])), 3),
        "compile_s_max": round(max(r["compile_s"] for r in allr), 1),
        "received_bytes_a_rank": 3 * groups_n * rank_page,
        "ranks_moved": [i for i, r in enumerate(allr) if r["moved"]],
        "xprof": prof is not None,
    }
    ctx.log("TIME", rec)
    return rec


# ---------------------------------------------------------------------------
# HLO scan of rank 0's fold modules.
# ---------------------------------------------------------------------------


def scan_hlo(dump_dir, pool_shapes):
    """Per fold module: aliased parameters, copies of a pool's shape, the
    preallocated temp in HBM."""
    out = []
    for path in sorted(glob.glob(os.path.join(dump_dir, "*after_optimizations.txt"))):
        with open(path) as f:
            text = f.read()
        if "glm_dcp_fold" not in text:
            continue
        head = text.split("\n", 1)[0]
        m = re.search(r"input_output_alias=\{([^\n]*?)\}, entry", head) or re.search(
            r"input_output_alias=\{([^\n]*)\}", head
        )
        copies = []
        for line in text.splitlines():
            mm = re.search(r"= ((?:u32|u8)\[[\d,]+\])[^ ]* (copy|copy-start)\(", line)
            if mm and mm.group(1) in pool_shapes:
                copies.append(line.strip()[:200])
        temps: dict[int, int] = {}
        buf = path.replace(
            "after_optimizations.txt", "after_optimizations-buffer-assignment.txt"
        )
        if os.path.exists(buf):
            with open(buf) as f:
                for line in f:
                    mt = re.match(
                        r"allocation \d+: size (\d+), (color (\d+), )?page \d+, preallocated-temp",
                        line,
                    )
                    if mt:
                        temps[int(mt.group(3) or 0)] = int(mt.group(1))
        out.append(
            {
                "file": os.path.basename(path),
                "push": bool(
                    re.search(
                        r"custom_call_target=\"tpu_custom_call\"[^\n]*glm_dcp_fold_push|%glm_dcp_fold_push",
                        text,
                    )
                ),
                "aliased_params": len(re.findall(r": \(", m.group(1))) if m else 0,
                "pool_sized_copies": len(copies),
                "copies": copies[:4],
                "all_gather": len(re.findall(r" all-gather(-start)?\(", text)),
                "temp_hbm_bytes": temps.get(0),
                "temp_color1_bytes": temps.get(1),
            }
        )
    return out


def worker(argv: list[str]) -> int:
    args = _worker_args(argv)
    rank = int(os.environ["RANK"])
    import signal

    signal.alarm(args.timeout_s)
    dump_ranks = {
        int(x) for x in args.dump_ranks.split(",") if x.strip() and int(x) >= 0
    }
    if rank in dump_ranks and args.dump_dir:
        d = f"{args.dump_dir}/rank{rank}"
        os.makedirs(d, exist_ok=True)
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "")
            + f" --xla_dump_to={d} --xla_dump_hlo_as_text"
        ).strip()

    import torch
    import torch.distributed as dist
    import torch_tpu  # noqa: F401  # registers the tpu device

    t0 = time.perf_counter()
    dist.init_process_group(
        backend="tpu_dist",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=int(os.environ["WORLD_SIZE"]),
    )
    ctx = Ctx(args)
    ctx.gloo = dist.new_group(backend="gloo")
    ctx.torch, ctx.dist, ctx.device = torch, dist, torch.device("tpu")
    torch.empty((1,), device=ctx.device)
    import importlib.metadata as md

    vers = {}
    for name in ("torch_tpu", "libtpu", "jax", "jaxlib", "torch", "vllm"):
        try:
            vers[name] = md.version(name)
        except Exception:  # pylint: disable=broad-except
            vers[name] = None
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        dev = int(tpu_distributed.global_device_id())
    except Exception as exc:  # pylint: disable=broad-except
        dev = f"error {type(exc).__name__}: {exc}"
    ctx.log(
        "INIT",
        {
            "rank_device": gather(ctx, dev),
            "versions": vers,
            "init_s": round(time.perf_counter() - t0, 1),
        },
    )

    from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
    from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_lanes as gl
    from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_push as gp

    ctx.gf, ctx.gl, ctx.gp = gf, gl, gp
    rc = 0
    dump = (
        f"{args.dump_dir}/rank{rank}" if rank in dump_ranks and args.dump_dir else None
    )
    # Rank 0's dumped modules by the step that compiled them: "check:<arm>" or
    # "time:<arm>:<groups>".
    module_step: dict[str, str] = {}

    def note_modules(step):
        if dump is None:
            return
        for path in glob.glob(os.path.join(dump, "*after_optimizations.txt")):
            module_step.setdefault(os.path.basename(path), step)

    note_modules("before")
    with torch.no_grad():
        if not args.skip_check:
            for arm in [a.strip() for a in args.check_arms.split(",") if a.strip()]:
                try:
                    if not run_check(ctx, arm):
                        rc = 1
                    note_modules(f"check:{arm}")
                except Exception as exc:  # pylint: disable=broad-except
                    import traceback

                    traceback.print_exc()
                    ctx.log(
                        "CHECK",
                        {
                            "arm": arm,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {str(exc)[:3000]}",
                        },
                    )
                    rc = 1
        pools, forms = build_pools(ctx)
        for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
            for groups_n in [int(g) for g in args.groups.split(",") if g.strip()]:
                try:
                    run_time(ctx, arm, groups_n, pools, forms)
                    note_modules(f"time:{arm}:{groups_n}")
                except Exception as exc:  # pylint: disable=broad-except
                    import traceback

                    traceback.print_exc()
                    ctx.log(
                        "TIME",
                        {
                            "arm": arm,
                            "groups": groups_n,
                            "error": f"{type(exc).__name__}: {str(exc)[:3000]}",
                        },
                    )
                    rc = 1
        if rank in dump_ranks and args.dump_dir:
            shapes = set()
            for blocks in (args.blocks, check_plans(gf)[1]):
                for shape, dtype, _ in FORMS.values():
                    shapes.add(
                        ("u32" if dtype == "uint32" else "u8")
                        + "["
                        + ",".join(map(str, (blocks, *shape)))
                        + "]"
                    )
            hlo = scan_hlo(f"{args.dump_dir}/rank{rank}", shapes)
            for rec in hlo:
                rec["step"] = module_step.get(rec["file"], "?")
                rec["arm"] = rec["step"].split(":")[1] if ":" in rec["step"] else "?"
            os.makedirs(args.out_dir, exist_ok=True)
            with open(os.path.join(args.out_dir, f"hlo-rank{rank}.json"), "w") as f:
                json.dump(hlo, f, indent=1)
            for rec in hlo:
                print(f"HLO rank{rank} {json.dumps(rec, sort_keys=True)}", flush=True)
            arms = sorted({r["arm"] for r in hlo})
            for arm in arms:
                mods = [r for r in hlo if r["arm"] == arm]
                print(
                    f"POOL_COPIES arm={arm} read={sum(r['pool_sized_copies'] for r in mods)} "
                    f"expected=0 modules={len(mods)} "
                    f"aliased_params={sorted({r['aliased_params'] for r in mods})}",
                    flush=True,
                )
            served = [r for r in hlo if r["arm"] == "push"]
            print(
                f"POOL_COPIES read={sum(r['pool_sized_copies'] for r in served)} expected=0 "
                f"(the served program, arm push: {len(served)} modules)",
                flush=True,
            )
    barrier(ctx)
    ctx.log("DONE", {"rc": rc, "wall_s": round(time.perf_counter() - t0, 1)})
    return rc


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("launch", "worker"):
        print(__doc__)
        return 2
    if sys.argv[1] == "launch":
        return launch(sys.argv[2:])
    return worker(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
