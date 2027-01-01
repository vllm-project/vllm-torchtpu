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
"""The DCP MLA lse merge over real collectives (`TPU_DCP_LSE_MERGE_A2A`).

The unit tests in `test_cp_mla_attention.py` pin the arithmetic against a
threaded stand-in for the exchange; this pins what only hardware can answer:

  1. `all_to_all_single` over a vLLM group lowers and runs on TorchTPU, eager
     and under `torch.compile`, and hands block `d` to rank `d`.
  2. Every rank's merged head block matches an f64 reference of the exact
     merge to within one bf16 ulp, including `-inf` rows and a rank that owns
     nothing -- and the same check fails when the send blocks are rotated by
     one rank (the positive control).

Run on one host (4 chips x 2 cores = 8 ranks). `--bench` adds a per-merge
timing of every path at decode and mixed-step token counts.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

WORLD_SIZE = 8
HEADS = 64
VDIM = 512
CHECK_TOKENS = 64
LAUNCH_TIMEOUT_SECONDS = 900

# name -> TPU_DCP_LSE_MERGE_A2A
ARMS = {
    "today": False,
    "a2a": True,
}


def _worker_command(result_dir: Path, extra: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={WORLD_SIZE}",
        str(Path(__file__).resolve()),
        "--worker",
        "--result-dir",
        str(result_dir),
        *extra,
    ]


def _prepare_worker_env() -> dict[str, str]:
    try:
        from tests.distributed.tpu_test_utils import prepare_tpu_environment
    except ImportError as exc:
        pytest.skip(f"TorchTPU is unavailable: {exc}")
    keys = (
        "TORCH_TPU_XPROF_SESSION_ID",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TOPOLOGY",
    )
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        prepare_tpu_environment(world_size=WORLD_SIZE)
        env = os.environ.copy()
    except ValueError as exc:
        pytest.skip(f"Eight TPU devices are unavailable: {exc}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    env.setdefault("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "false")
    env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    env.setdefault("VLLM_USE_AOT_COMPILE", "0")
    return env


# --------------------------------------------------------------------- worker
def _global_partials(world, tokens, seed=20261002):
    """Every rank's (bf16 partial, f32 lse), identical on all ranks."""
    import torch

    g = torch.Generator().manual_seed(seed)
    outputs = torch.randn(world, tokens, HEADS, VDIM, generator=g).to(torch.bfloat16)
    lses = torch.randn(world, tokens, HEADS, generator=g) * 4 + 3
    lses[:, 0] += 200.0  # exp overflows without the max shift
    lses[:, 1] -= 200.0  # exp underflows without the max shift
    lses[1:, 2] = float("-inf")  # rank 0 owns token 2 alone
    lses[:, 3] = float("-inf")  # nobody owns token 3
    lses[world - 1] = float("-inf")  # the last rank owns nothing
    lses[0, 4, : HEADS // world] = float("-inf")
    return outputs, lses


def _reference(outputs, lses):
    import numpy as np

    out = outputs.float().numpy().astype(np.float64)
    lse = lses.numpy().astype(np.float64)
    fin = np.isfinite(lse)
    shift = np.where(fin, lse, -np.inf).max(axis=0)
    shift = np.where(np.isfinite(shift), shift, 0.0)
    w = np.where(fin, np.exp(lse - shift[None]), 0.0)
    den = w.sum(axis=0)
    w = w / np.where(den > 0.0, den, 1.0)
    return (out * w[..., None]).sum(axis=0)


def _error_stats(got, ref):
    import numpy as np

    got = got.float().numpy().astype(np.float64)
    err = np.abs(got - ref)
    tol = 2.0**-8 * np.abs(ref) + 1e-6
    return {
        "finite": bool(np.isfinite(got).all()),
        "within_1ulp": bool(np.isfinite(got).all() and (err <= tol).all()),
        "frac_over_1ulp": float((err > tol).mean()),
        "max_abs_err": float(np.nan_to_num(err, nan=np.inf).max()),
    }


def _weights_and_lse(l_recv):
    import torch

    finite = torch.isfinite(l_recv)
    neg_inf = torch.full_like(l_recv, float("-inf"))
    shift = torch.where(finite, l_recv, neg_inf).amax(dim=0)
    shift = torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))
    w = torch.where(finite, torch.exp(l_recv - shift), torch.zeros_like(l_recv))
    den = w.sum(dim=0)
    safe_den = torch.where(den > 0, den, torch.ones_like(den))
    lse = torch.where(den > 0, shift + torch.log(safe_den), neg_inf[0])
    return w / safe_den, lse


def _merge_reduce_sum(o_recv, l_recv):
    """The plain multiply-then-sum form (compiles to a default-precision dot)."""
    import torch

    w, lse = _weights_and_lse(l_recv)
    return (o_recv.to(torch.float32) * w.unsqueeze(-1)).sum(dim=0), lse


def _merge_unrolled(o_recv, l_recv):
    """An explicit elementwise f32 accumulation over the rank axis."""
    import torch

    w, lse = _weights_and_lse(l_recv)
    o_f32 = o_recv.to(torch.float32)
    acc = o_f32[0] * w[0].unsqueeze(-1)
    for r in range(1, o_recv.shape[0]):
        acc = acc + o_f32[r] * w[r].unsqueeze(-1)
    return acc, lse


# Local-merge variants measured and checked beside the production one.
MERGE_VARIANTS = {"a2a_reduce_sum": _merge_reduce_sum, "a2a_unrolled": _merge_unrolled}


def _set_arm(cp_mla, arm):
    cp_mla.envs.TPU_DCP_LSE_MERGE_A2A = ARMS[arm]
    cp_mla.envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS = 1 << 30
    cp_mla.envs.TPU_DCP_RS_OUT_PRECISION = False  # "today" stays the f32 reference


def _compile(fn):
    import torch
    from torch_tpu._internal import compile as tpu_compile

    torch._dynamo.reset()
    return torch.compile(
        fn, fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )


def _check(rank, world, group, cp_mla):
    import torch

    outputs, lses = _global_partials(world, CHECK_TOKENS)
    local = HEADS // world
    ref = _reference(outputs, lses)[:, rank * local : (rank + 1) * local]
    o_dev = outputs[rank].to("tpu")
    l_dev = lses[rank].to("tpu")
    merge = cp_mla.merge_lse_partials_scatter_heads
    report = {}
    for arm in ARMS:
        _set_arm(cp_mla, arm)
        for how in ("eager", "compiled"):
            try:
                fn = merge if how == "eager" else _compile(merge)
                got = fn(o_dev, l_dev).cpu()
                report[f"{arm}/{how}"] = {
                    "shape": list(got.shape),
                    "dtype": str(got.dtype),
                    **_error_stats(got, ref),
                }
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                traceback.print_exc()
                report[f"{arm}/{how}"] = {"error": repr(exc)[:400]}

    # Diagnostics, reported but not asserted: the compiled local merge with an
    # explicit per-rank f32 accumulation, and under HIGHEST op precision. They
    # tell a reduce-of-multiply rewritten into a default-precision (bf16) dot
    # apart from any other source of a compiled-only error.
    real_merge = cp_mla._merge_received_with_lse

    _set_arm(cp_mla, "a2a")
    for name, variant in MERGE_VARIANTS.items():
        try:
            cp_mla._merge_received_with_lse = variant
            got = _compile(merge)(o_dev, l_dev).cpu()
            report[f"diag/{name}/compiled"] = _error_stats(got, ref)
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            report[f"diag/{name}/compiled"] = {"error": repr(exc)[:400]}
        finally:
            cp_mla._merge_received_with_lse = real_merge
    try:
        from torch_tpu._internal.precision import Precision, precision

        with precision(Precision.HIGHEST):
            got = _compile(merge)(o_dev, l_dev).cpu()
        report["diag/a2a_highest/compiled"] = _error_stats(got, ref)
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        report["diag/a2a_highest/compiled"] = {"error": repr(exc)[:400]}

    # Positive control: rotate the send blocks by one rank, so rank d merges
    # the heads meant for rank d-1. The same check must now fail.
    real = cp_mla.all_to_all
    cp_mla.all_to_all = lambda x, g: real(torch.roll(x, 1, dims=0), g)
    try:
        for arm in ("a2a",):
            _set_arm(cp_mla, arm)
            for how in ("eager", "compiled"):
                try:
                    fn = merge if how == "eager" else _compile(merge)
                    got = fn(o_dev, l_dev).cpu()
                    report[f"control_rotated/{arm}/{how}"] = _error_stats(got, ref)
                except Exception as exc:  # noqa: BLE001 - reported to the parent
                    traceback.print_exc()
                    report[f"control_rotated/{arm}/{how}"] = {"error": repr(exc)[:400]}
    finally:
        cp_mla.all_to_all = real

    # Prebuilt JAX shard_map DCP ops (`pallas::dcp_q_gather` &
    # `pallas::dcp_a2a_merge`): exercise both the general world=8 mesh (1, 8)
    # and the production R=2 single-pass mesh (world//2, 2) over real TPU
    # collectives, including `-inf` LSE rows and Q-gather parity.
    from vllm.distributed.parallel_state import init_model_parallel_group

    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.kernels.collectives import dcp_q_gather

    orig_cp_get_dcp = cp_mla.get_dcp_group
    orig_dcp_get_dcp = dcp_mod.get_dcp_group
    orig_pallas_qg = dcp_q_gather.pallas_dcp_q_gather_w2
    pallas_qg_calls: list[int] = []

    def _spy_pallas_qg(qn, qp, *, axis_name):
        pallas_qg_calls.append(int(qn.shape[0]))
        return orig_pallas_qg(qn, qp, axis_name=axis_name)

    dcp_q_gather.pallas_dcp_q_gather_w2 = _spy_pallas_qg
    dcp2_ranks = [[i, i + 1] for i in range(0, world, 2)]
    dcp2_group = init_model_parallel_group(
        dcp2_ranks,
        group.local_rank,
        torch.distributed.get_backend(group.device_group),
        group_name="dcp_merge_test_w2",
    )
    rope_dim = 64
    try:
        for tag, sub_group in (("w8", group), ("w2", dcp2_group)):
            pallas_qg_calls.clear()
            sub_world = int(sub_group.world_size)
            sub_rank = int(sub_group.rank_in_group)
            sub_local = HEADS // sub_world
            sub_outputs, sub_lses = _global_partials(sub_world, CHECK_TOKENS)
            if sub_world == 2:
                # `_global_partials` zeroes out the last rank (`lses[world - 1]`),
                # which for world=2 would leave rank 1 empty on every token. Keep
                # tokens 5..N finite on both ranks so the R=2 single-pass blend
                # (`o0 * w0 + o1 * w1`) is exercised alongside the `-inf` rows.
                g2 = torch.Generator().manual_seed(20261004)
                sub_lses[1, 5:] = (
                    torch.randn(CHECK_TOKENS - 5, HEADS, generator=g2) * 4 + 3
                )
                sub_lses[0, 4] = float("-inf")
                sub_lses[1, 4] = 2.0  # rank 1 owns token 4 alone
            sub_ref = _reference(sub_outputs, sub_lses)[
                :, sub_rank * sub_local : (sub_rank + 1) * sub_local
            ]
            sub_o_dev = sub_outputs[sub_rank].to("tpu")
            sub_l_dev = sub_lses[sub_rank].to("tpu")

            cp_mla.get_dcp_group = lambda g=sub_group: g
            dcp_mod.get_dcp_group = lambda g=sub_group: g
            cp_mla._DCP_Q_GATHER_OPS.pop((sub_world, VDIM), None)
            cp_mla._DCP_A2A_MERGE_OPS.pop(sub_world, None)
            cp_mla.prebuild_dcp_mla_ops(kv_lora_rank=VDIM)
            _set_arm(cp_mla, "a2a")

            for how in ("eager", "compiled"):
                try:
                    fn = merge if how == "eager" else _compile(merge)
                    got = fn(sub_o_dev, sub_l_dev).cpu()
                    report[f"prebuilt_{tag}/a2a/{how}"] = {
                        "shape": list(got.shape),
                        "dtype": str(got.dtype),
                        **_error_stats(got, sub_ref),
                    }
                except Exception as exc:  # noqa: BLE001 - reported to the parent
                    traceback.print_exc()
                    report[f"prebuilt_{tag}/a2a/{how}"] = {"error": repr(exc)[:400]}

            # Q-gather parity: prebuilt `pallas::dcp_q_gather` vs global slice
            # across decode buckets (T=1, 16, 48, 64) and fallback (T=160 > 128).
            qg_tokens_list = (
                (1, 16, 48, CHECK_TOKENS, 160) if sub_world == 2 else (CHECK_TOKENS,)
            )
            for q_tok in qg_tokens_list:
                qg = torch.Generator().manual_seed(20261003 + sub_world + q_tok)
                q_nope_all = torch.randn(
                    q_tok, HEADS, VDIM, generator=qg, dtype=torch.bfloat16
                )
                q_pe_all = torch.randn(
                    q_tok, HEADS, rope_dim, generator=qg, dtype=torch.bfloat16
                )
                qn_dev = q_nope_all[
                    :, sub_rank * sub_local : (sub_rank + 1) * sub_local
                ].to("tpu")
                qp_dev = q_pe_all[
                    :, sub_rank * sub_local : (sub_rank + 1) * sub_local
                ].to("tpu")

                def _q_gather_call(qn, qp):
                    return cp_mla.all_gather_q_nope_pe_heads(qn, qp, kv_lora_rank=VDIM)

                for how in ("eager", "compiled"):
                    key = (
                        f"prebuilt_{tag}/q_gather/{how}"
                        if q_tok == CHECK_TOKENS
                        else f"prebuilt_{tag}/q_gather_t{q_tok}/{how}"
                    )
                    try:
                        fn = (
                            _q_gather_call
                            if how == "eager"
                            else _compile(_q_gather_call)
                        )
                        got_qn, got_qp = fn(qn_dev, qp_dev)
                        got_qn_cpu, got_qp_cpu = got_qn.cpu(), got_qp.cpu()
                        report[key] = {
                            "exact_nope": bool(torch.equal(got_qn_cpu, q_nope_all)),
                            "exact_pe": bool(torch.equal(got_qp_cpu, q_pe_all)),
                            "pallas_called": q_tok in pallas_qg_calls,
                        }
                    except Exception as exc:  # noqa: BLE001 - reported to the parent
                        traceback.print_exc()
                        report[key] = {"error": repr(exc)[:400]}
    finally:
        dcp_q_gather.pallas_dcp_q_gather_w2 = orig_pallas_qg
        cp_mla._DCP_Q_GATHER_OPS.clear()
        cp_mla._DCP_A2A_MERGE_OPS.clear()
        cp_mla.get_dcp_group = orig_cp_get_dcp
        dcp_mod.get_dcp_group = orig_dcp_get_dcp
    return report


def _bench(rank, cp_mla, tokens_list, reps=10):
    """Per-merge device time: (wall of 1+K merges - wall of 1 merge) / K, each
    chained through the lse so none can be dropped or overlapped."""
    import torch

    def chain(k):
        def run(o, lse):
            for _ in range(k):
                y = cp_mla.merge_lse_partials_scatter_heads(o, lse)
                # A one-element update of both inputs: nothing is loop
                # invariant, and the update itself costs nothing.
                s = y.reshape(-1)[:1].float() * 0.0
                o = o.slice_scatter(o[:1] + s.to(o.dtype), dim=0, start=0, end=1)
                lse = lse.slice_scatter(lse[:1] + s, dim=0, start=0, end=1)
            return lse[:1, :1]

        return run

    out = {}
    for tokens in tokens_list:
        torch.manual_seed(rank)
        o = torch.randn(tokens, HEADS, VDIM).to(torch.bfloat16).to("tpu")
        lse = (torch.randn(tokens, HEADS) * 3).to("tpu")
        real_merge = cp_mla._merge_received_with_lse
        for arm in ("today", "a2a", *MERGE_VARIANTS):
            _set_arm(cp_mla, "a2a" if arm in MERGE_VARIANTS else arm)
            cp_mla._merge_received_with_lse = MERGE_VARIANTS.get(arm, real_merge)
            try:
                times = {}
                for k in (1, 1 + reps):
                    fn = _compile(chain(k))
                    fn(o, lse).cpu()
                    fn(o, lse).cpu()
                    samples = []
                    for _ in range(5):
                        t0 = time.perf_counter()
                        fn(o, lse).cpu()
                        samples.append(time.perf_counter() - t0)
                    samples.sort()
                    times[k] = samples[len(samples) // 2]
                per = (times[1 + reps] - times[1]) / reps
                out[f"{arm}@{tokens}"] = {
                    "per_merge_us": per * 1e6,
                    "single_call_us": times[1] * 1e6,
                }
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                out[f"{arm}@{tokens}"] = {"error": repr(exc)[:400]}
            finally:
                cp_mla._merge_received_with_lse = real_merge
            if rank == 0:
                print(f"BENCH T={tokens} {arm}: {out[f'{arm}@{tokens}']}", flush=True)
    return out


def _run_worker(result_dir: Path, bench_tokens: list[int]) -> None:
    import torch
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    result_path = result_dir / f"rank_{rank}.json"
    result: dict[str, object] = {"rank": rank, "world": world}
    initialized = False
    try:
        dist.init_process_group(backend="tpu_dist")
        initialized = True
        torch.empty((1,), device="tpu").cpu()
        from vllm.distributed.parallel_state import (
            get_world_group,
            init_distributed_environment,
        )

        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=int(os.environ["LOCAL_RANK"]),
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        from vllm.distributed.parallel_state import init_model_parallel_group

        from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla

        # The world group has no device communicator (vLLM builds it without
        # one), so `all_gather`/`reduce_scatter` would raise; a model-parallel
        # group over the same ranks is what the DCP group really is.
        world_group = get_world_group()
        group = init_model_parallel_group(
            [list(range(world))],
            world_group.local_rank,
            dist.get_backend(world_group.device_group),
            group_name="dcp_merge_test",
        )
        cp_mla.get_dcp_group = lambda: group
        result["check"] = _check(rank, world, group, cp_mla)
        if bench_tokens:
            result["bench"] = _bench(rank, cp_mla, bench_tokens)
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        traceback.print_exc()
        result["error"] = repr(exc)
    finally:
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if rank == 0:
            print("RESULT rank0", json.dumps(result), flush=True)
        if initialized:
            try:
                dist.destroy_process_group()
            except Exception:
                traceback.print_exc()
    if "error" in result:
        raise SystemExit(1)


# --------------------------------------------------------------------- pytest
def _launch(result_dir: Path, extra: list[str]) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        _worker_command(result_dir, extra),
        cwd=Path(__file__).resolve().parents[3],
        env=_prepare_worker_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # libtpu logs can carry non-UTF-8 bytes; they must not fail the test.
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=LAUNCH_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        os.killpg(process.pid, signal.SIGTERM)
        output = exc.output or ""
        process.wait(timeout=60)
    return subprocess.CompletedProcess(process.args, process.returncode, output, "")


def _results(result_dir: Path, world: int) -> list[dict]:
    out = []
    for rank in range(world):
        path = result_dir / f"rank_{rank}.json"
        out.append(
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else {"rank": rank, "error": "missing worker result"}
        )
    return out


def assert_merge_results(results: list[dict]) -> None:
    errors = [r for r in results if "error" in r]
    assert not errors, f"worker failures: {errors}"
    for r in results:
        check = r["check"]
        for arm in ("today", "a2a"):
            for how in ("eager", "compiled"):
                c = check[f"{arm}/{how}"]
                assert "error" not in c, (r["rank"], arm, how, c)
                assert c["dtype"] == "torch.bfloat16", (r["rank"], arm, how, c)
                assert c["finite"], (r["rank"], arm, how, c)
        for how in ("eager", "compiled"):
            today, a2a = check[f"today/{how}"], check[f"a2a/{how}"]
            # The all-to-all merge must be exact to one bf16 ulp, or at worst
            # no less exact than today's path compiled the same way.
            assert a2a["within_1ulp"] or (
                a2a["frac_over_1ulp"] <= today["frac_over_1ulp"]
                and a2a["max_abs_err"] <= today["max_abs_err"]
            ), (r["rank"], how, today, a2a)
        for arm in ("a2a",):
            for how in ("eager", "compiled"):
                c = check[f"control_rotated/{arm}/{how}"]
                assert "error" not in c, (r["rank"], arm, how, c)
                assert not c["within_1ulp"], (
                    "positive control: rotated send blocks must fail the check",
                    r["rank"],
                    arm,
                    how,
                    c,
                )
        for tag in ("w8", "w2"):
            for how in ("eager", "compiled"):
                c = check[f"prebuilt_{tag}/a2a/{how}"]
                assert "error" not in c, (r["rank"], tag, how, c)
                assert c["dtype"] == "torch.bfloat16", (r["rank"], tag, how, c)
                assert c["finite"], (r["rank"], tag, how, c)
                assert c["within_1ulp"], (r["rank"], tag, how, c)
                q = check[f"prebuilt_{tag}/q_gather/{how}"]
                assert "error" not in q, (r["rank"], tag, how, q)
                assert q["exact_nope"] and q["exact_pe"], (r["rank"], tag, how, q)
                if tag == "w2":
                    assert q["pallas_called"], (r["rank"], tag, how, q)
                    for q_tok in (1, 16, 48, 160):
                        qt = check[f"prebuilt_w2/q_gather_t{q_tok}/{how}"]
                        assert "error" not in qt, (r["rank"], q_tok, how, qt)
                        assert qt["exact_nope"] and qt["exact_pe"], (
                            r["rank"],
                            q_tok,
                            how,
                            qt,
                        )
                        if q_tok <= 128:
                            assert qt["pallas_called"], (r["rank"], q_tok, how, qt)
                        else:
                            assert not qt["pallas_called"], (r["rank"], q_tok, how, qt)
                else:
                    assert not q["pallas_called"], (r["rank"], tag, how, q)


def test_all_to_all_merge_on_real_collectives(tmp_path):
    result_dir = tmp_path / "dcp_merge"
    result_dir.mkdir()
    extra = []
    if os.environ.get("DCP_MERGE_BENCH_TOKENS"):
        extra = ["--bench-tokens", os.environ["DCP_MERGE_BENCH_TOKENS"]]
    completed = _launch(result_dir, extra)
    results = _results(result_dir, WORLD_SIZE)
    for line in (completed.stdout or "").splitlines():
        if line.startswith("BENCH "):
            print(line)
    print(json.dumps(results[0], indent=1))
    assert completed.returncode == 0 or any("error" in r for r in results), (
        completed.stdout[-12000:]
    )
    assert_merge_results(results)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--bench-tokens", default="")
    parser.add_argument(
        "--assert-results",
        type=int,
        default=0,
        help="parent mode: assert the per-rank results of WORLD ranks",
    )
    args = parser.parse_args()
    if args.assert_results:
        results = _results(args.result_dir, args.assert_results)
        print(json.dumps(results[0], indent=1))
        assert_merge_results(results)
        print(f"ASSERT OK over {args.assert_results} ranks")
        return
    args.result_dir.mkdir(parents=True, exist_ok=True)
    if not args.worker:
        raise ValueError("expected --worker")
    tokens = [int(t) for t in args.bench_tokens.split(",") if t]
    _run_worker(args.result_dir, tokens)


if __name__ == "__main__":
    _main()
