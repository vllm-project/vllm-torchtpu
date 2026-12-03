"""Fused MoE kernel through the engine's torch_tpu path, on one 8-chip host.

Eight processes, one chip each, in a torch.distributed "tpu_dist" world with a
real vLLM EP group -- the way the engine's decode ranks run. Each rank holds 12
fp4 experts as torch tensors on the tpu device (float4_e2m1fn_x2, the decode
layout of the MXFP4 method) and calls the engine's op: fused_moe_ep.fused_moe_ep
-> the jax_op built by fused_moe_ep._build_op (the same builder
prebuild_fused_moe_ep ends in; prebuild's admission checks need a model and are
skipped).

Same sizes and the same x / router logits as time_moe_tiles.py (uniform
routing): hidden 5120, inter 2048, top-6, softmax + renormalize, silu.

ms/layer = (t[L_HI layers] - t[L_LO layers]) / (L_HI - L_LO): a forward chains L
layers (x_next = x + 0 * y); each t is the min over REPS calls, on rank 0.
  compile: torch.compile(backend="tpu"), the L layers unrolled in one graph.
  eager:   the same Python loop run op by op.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

HID, INTER, EP, G_LOCAL, TOPK, QB = 5120, 2048, 8, 12, 6, 512
E = EP * G_LOCAL


def launcher(argv):
    import torch
    import torch_tpu  # noqa: F401

    torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=EP)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc-per-node={EP}",
           os.path.abspath(__file__), "--worker", *argv]
    raise SystemExit(subprocess.call(cmd, env=env))


def worker(args):
    import torch
    import vllm_torchtpu  # noqa: F401  (env_override: the engine's libtpu defaults, before the client exists)
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    rank = int(os.environ["RANK"])
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    dist.init_process_group(backend="tpu_dist")
    torch.empty((1,), device="tpu").cpu()
    from vllm.distributed import parallel_state

    parallel_state.init_distributed_environment(
        world_size=EP, rank=rank, local_rank=rank, distributed_init_method="env://", backend="tpu_dist")
    parallel_state._EP = parallel_state.init_model_parallel_group(
        [list(range(EP))], rank, "tpu_dist", group_name="ep", use_device_communicator=False)
    parallel_state._TP = parallel_state.init_model_parallel_group(
        [[r] for r in range(EP)], rank, "tpu_dist", group_name="tp", use_device_communicator=False)

    from torch_tpu._internal import sync
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import fused_moe_ep as bridge

    mesh = bridge.build_ep_mesh()
    idx = int(bridge.ep_mesh_index())
    dev = torch.device("tpu")
    bridge._RANK_BUFFER = torch.tensor([[idx]], dtype=torch.int32, device=dev)
    op = bridge._build_op(mesh, TOPK, True, "silu", bridge._mesh_expert_order(EP), True, "fp4", QB)
    owner = type("Owner", (), {})()
    setattr(owner, bridge.FUSED_MOE_EP_OP_ATTR, op)
    say(f"LIBTPU_INIT_ARGS: {os.environ.get('LIBTPU_INIT_ARGS')}")
    say(f"rank0 mesh index={idx} mesh={mesh.shape} rungs_override={envs.MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE} "
        f"cap_override={envs.VLLM_DSV41_MOE_V2_CAPACITY} prefill_role={bridge._prefill_role()} op={type(op).__name__}")

    # This rank's 12 experts, as the decode tree stores them: two fp4 values per byte.
    rng = np.random.default_rng(100 + idx)
    w1 = torch.from_numpy(rng.integers(0, 256, (G_LOCAL, HID, INTER), dtype=np.uint8)).to(dev).view(torch.float4_e2m1fn_x2)
    w2 = torch.from_numpy(rng.integers(0, 256, (G_LOCAL, INTER, HID // 2), dtype=np.uint8)).to(dev).view(torch.float4_e2m1fn_x2)
    s1 = torch.from_numpy(rng.uniform(0.01, 0.02, (G_LOCAL, HID // QB, 1, 2 * INTER)).astype(np.float32)).to(dev)
    s2 = torch.from_numpy(rng.uniform(0.01, 0.02, (G_LOCAL, INTER // QB, 1, HID)).astype(np.float32)).to(dev)
    sync.synchronize([w1, w2, s1, s2], wait=True)
    say(f"weights on device: w1 {tuple(w1.shape)} {w1.dtype}, w2 {tuple(w2.shape)}, s1 {tuple(s1.shape)}, s2 {tuple(s2.shape)}")

    class Chain(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            for k, v in (("w1", w1), ("w2", w2), ("s1", s1), ("s2", s2)):
                self.register_buffer(k, v, persistent=False)

        def forward(self, x, logits):
            cur, y = x, x
            for _ in range(self.n):
                y = bridge.fused_moe_ep(owner, cur, self.w1, self.w2, self.s1, self.s2, logits)
                cur = x + (y * 0).to(x.dtype)
            return y

    def run(f, x, logits):
        with torch.no_grad():
            return float(f(x, logits).float().abs().mean().cpu())

    for t_rank in args.tokens:
        # The same global x and logits as time_moe_tiles.py's uniform case; this rank takes its mesh slice.
        T = t_rank * EP
        g_rng = np.random.default_rng(7 + t_rank)
        xg = (g_rng.standard_normal((T, HID), dtype=np.float32) / 10)
        gg = g_rng.standard_normal((T, E), dtype=np.float32)
        sl = slice(idx * t_rank, (idx + 1) * t_rank)
        x = torch.from_numpy(xg[sl]).to(torch.bfloat16).to(dev)
        logits = torch.from_numpy(gg[sl]).to(dev)
        sync.synchronize([x, logits], wait=True)
        for mode in args.modes:
            lo, hi = (args.eager_lens if mode == "eager" else args.compile_lens)
            res = {}
            try:
                for n in (lo, hi):
                    m = Chain(n)
                    f = torch.compile(m, backend="tpu", fullgraph=True, dynamic=False) if mode == "compile" else m
                    t0 = time.perf_counter()
                    val = run(f, x, logits)
                    val = run(f, x, logits)
                    first = time.perf_counter() - t0
                    ts = []
                    for _ in range(args.reps):
                        t0 = time.perf_counter()
                        val = run(f, x, logits)
                        ts.append(time.perf_counter() - t0)
                    res[n] = (min(ts), sorted(ts)[len(ts) // 2], first, val)
                d = hi - lo
                say(f"OK   torch_{mode:7s} tokens/rank={t_rank:3d}: {(res[hi][0] - res[lo][0]) / d * 1e3:7.3f} ms/layer "
                    f"(from medians {(res[hi][1] - res[lo][1]) / d * 1e3:7.3f}; t{lo}={res[lo][0] * 1e3:.2f} ms t{hi}={res[hi][0] * 1e3:.2f} ms; "
                    f"warmup {res[lo][2]:.0f}s/{res[hi][2]:.0f}s) |y|mean={res[hi][3]:.4g}")
            except BaseException:  # noqa: BLE001
                say(f"FAIL torch_{mode} tokens/rank={t_rank}: {' '.join(traceback.format_exc().split())[-1500:]}")
                raise
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--tokens", type=lambda s: [int(v) for v in s.split(",")], default=[192, 384])
    ap.add_argument("--modes", type=lambda s: s.split(","), default=["eager", "compile"])
    ap.add_argument("--eager-lens", type=lambda s: [int(v) for v in s.split(",")], default=[3, 23])
    ap.add_argument("--compile-lens", type=lambda s: [int(v) for v in s.split(",")], default=[2, 10])
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    if a.worker:
        worker(a)
    else:
        launcher([v for v in sys.argv[1:] if v != "--worker"])
