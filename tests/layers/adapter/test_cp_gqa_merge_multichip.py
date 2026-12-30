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
"""Multi-chip TPU test for GQA DCP packed all_to_all merge (`prebuild_packed_a2a_op`).

The CPU unit tests in `test_dcp_comm_opts.py` verify `_packed_a2a_merge_local`
under CPU `jax.shard_map` and `prebuild_packed_a2a_op` under `FakeTensorMode`.
This pins what only real TPU collectives and `pallas.jax_op` execution can:

  1. `prebuild_packed_a2a_op(group)` builds a `pallas.jax_op` over
     `get_or_create_dcp_mesh()` with `P((dcp_lane, dcp), None, None)` specs and
     routes each rank's `[T, H*dcp, D]` partial to its own `[T, H, D]` heads.
  2. Every rank's eager and compiled `cp_lse_packed_a2a` output matches
     `cp_lse_ag_out_rs` and an f64 reference (including `-inf` / NaN rows and
     both `float32` and `bfloat16` LSE), and fails when rank partials are
     misrouted (positive control).
  3. Tokens > 512 fall back to `cp_lse_ag_out_rs` with `rs_dtype=bfloat16` and
     `weight_in_out_dtype=True`.

Run on one host (4 chips x 2 cores = 8 ranks, 4 lanes x DCP=2).
"""

import argparse
import json
import os
import traceback
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

WORLD_SIZE = 8
DCP_SIZE = 2
NUM_LANES = WORLD_SIZE // DCP_SIZE
LOCAL_HEADS = 4
TOTAL_HEADS = LOCAL_HEADS * DCP_SIZE
VDIM = 128
CHECK_TOKENS = 64
FALLBACK_TOKENS = 576
# Keep under the TPU multichip lanes' pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


# --------------------------------------------------------------------- worker
def _global_partials(lane: int, tokens: int, lse_dtype_name: str, seed: int = 20261230):
    """Per-lane `(bf16 partial, lse)` across `DCP_SIZE` ranks."""
    import torch

    lse_dtype = torch.float32 if lse_dtype_name == "float32" else torch.bfloat16
    g = torch.Generator().manual_seed(seed + lane * 17 + tokens)
    outputs = torch.randn(
        DCP_SIZE, tokens, TOTAL_HEADS, VDIM, generator=g, dtype=torch.bfloat16
    )
    lses = (
        torch.randn(DCP_SIZE, tokens, TOTAL_HEADS, generator=g, dtype=torch.float32) * 4
        + 3
    )
    lses[:, 0] += 200.0
    lses[:, 1] -= 200.0
    lses[1:, 2] = float("-inf")
    outputs[1:, 2] = float("nan")
    lses[:, 3] = float("-inf")  # all ranks -inf
    outputs[:, 3] = float("nan")
    lses[0, 4, :LOCAL_HEADS] = float("-inf")
    outputs[0, 4, :LOCAL_HEADS] = float("nan")
    return outputs, lses.to(lse_dtype)


def _reference(outputs, lses):
    import numpy as np

    out = outputs.float().numpy().astype(np.float64)
    lse = lses.float().numpy().astype(np.float64)
    fin = np.isfinite(lse)
    shift = np.where(fin, lse, -np.inf).max(axis=0)
    shift = np.where(np.isfinite(shift), shift, 0.0)
    w = np.where(fin, np.exp(lse - shift[None]), 0.0)
    den = w.sum(axis=0)
    w = w / np.where(den > 0.0, den, 1.0)
    safe_out = np.where(w[..., None] > 0.0, out, 0.0)
    terms = safe_out * w[..., None]
    return terms.sum(axis=0), np.abs(terms).sum(axis=0)


def _error_stats(got, ref, *, abs_term_sum=None, rel_tol=2.0**-7):
    import numpy as np

    got = got.float().numpy().astype(np.float64)
    err = np.abs(got - ref)
    scale = np.abs(ref) if abs_term_sum is None else abs_term_sum
    tol = rel_tol * scale + 1e-5
    return {
        "finite": bool(np.isfinite(got).all()),
        "within_1ulp": bool(np.isfinite(got).all() and (err <= tol).all()),
        "max_abs_err": float(np.nan_to_num(err, nan=np.inf).max()),
    }


def _compile(fn):
    import torch
    from torch_tpu._internal import compile as tpu_compile

    torch._dynamo.reset()
    return torch.compile(
        fn, fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )


def _check(rank: int, group) -> dict[str, object]:
    import torch

    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.distributed import dcp_comm

    lane, dcp_rank = divmod(rank, DCP_SIZE)
    prebuilt_op = dcp_comm.prebuild_packed_a2a_op(group)
    assert prebuilt_op is not None

    report: dict[str, object] = {}
    with shape_variants.warmup():
        for lse_dtype_name in ("float32", "bfloat16"):
            outputs, lses = _global_partials(lane, CHECK_TOKENS, lse_dtype_name)
            head_slice = slice(dcp_rank * LOCAL_HEADS, (dcp_rank + 1) * LOCAL_HEADS)
            ref_full, _ = _reference(outputs, lses)
            ref = ref_full[:, head_slice]
            o_dev = outputs[dcp_rank].to("tpu")
            l_dev = lses[dcp_rank].to("tpu")

            def _packed(o, l_t):
                return dcp_comm.cp_lse_packed_a2a(
                    o,
                    l_t,
                    group,
                    prebuilt_op=prebuilt_op,
                    rs_dtype=torch.bfloat16,
                    weight_in_out_dtype=True,
                )

            def _ag_out_rs(o, l_t):
                return dcp_comm.cp_lse_ag_out_rs(
                    o, l_t, group, return_lse=True, rs_dtype=None
                )

            for how in ("eager", "compiled"):
                fn_packed = _packed if how == "eager" else _compile(_packed)
                fn_ref = _ag_out_rs if how == "eager" else _compile(_ag_out_rs)
                got_o, got_l = fn_packed(o_dev, l_dev)
                ref_o, ref_l = fn_ref(o_dev, l_dev)
                got_o_cpu = got_o.cpu()
                ref_o_cpu = ref_o.cpu()
                got_l_cpu = got_l.cpu()
                ref_l_cpu = ref_l.cpu()

                # Row 3 has -inf LSE on all ranks -> zero output and -inf merged LSE.
                all_neginf_clean = bool(
                    torch.all(got_o_cpu[3] == 0).item()
                    and torch.all(torch.isneginf(got_l_cpu[3])).item()
                )
                mask = torch.ones((CHECK_TOKENS,), dtype=torch.bool)
                mask[3] = False
                stats_ref = _error_stats(got_o_cpu[mask], ref[mask.numpy()])
                stats_ag = _error_stats(
                    got_o_cpu[mask], ref_o_cpu[mask].float().numpy()
                )
                lse_err = float((got_l_cpu[mask] - ref_l_cpu[mask]).abs().max().item())
                report[f"{lse_dtype_name}/{how}"] = {
                    "dtype": str(got_o_cpu.dtype),
                    "lse_dtype": str(got_l_cpu.dtype),
                    "shape": list(got_o_cpu.shape),
                    "all_neginf_clean": all_neginf_clean,
                    "lse_max_err": lse_err,
                    "vs_f64": stats_ref,
                    "vs_ag_out_rs": stats_ag,
                }

        # Fallback path (> 512 tokens) with bf16 reduce-scatter.
        outputs_fb, lses_fb = _global_partials(lane, FALLBACK_TOKENS, "float32")
        head_slice = slice(dcp_rank * LOCAL_HEADS, (dcp_rank + 1) * LOCAL_HEADS)
        ref_fb_full, abs_sum_fb_full = _reference(outputs_fb, lses_fb)
        ref_fb = ref_fb_full[:, head_slice]
        abs_sum_fb = abs_sum_fb_full[:, head_slice]
        o_fb = outputs_fb[dcp_rank].to("tpu")
        l_fb = lses_fb[dcp_rank].to("tpu")
        got_fb, got_l_fb = dcp_comm.cp_lse_packed_a2a(
            o_fb,
            l_fb,
            group,
            prebuilt_op=prebuilt_op,
            rs_dtype=torch.bfloat16,
            weight_in_out_dtype=True,
        )
        ref_fb_ag, ref_l_fb_ag = dcp_comm.cp_lse_ag_out_rs(
            o_fb,
            l_fb,
            group,
            return_lse=True,
            rs_dtype=torch.bfloat16,
            weight_in_out_dtype=True,
        )
        got_fb_cpu = got_fb.cpu()
        got_l_fb_cpu = got_l_fb.cpu()
        ref_fb_ag_cpu = ref_fb_ag.cpu()
        ref_l_fb_ag_cpu = ref_l_fb_ag.cpu()
        mask_fb = torch.ones((FALLBACK_TOKENS,), dtype=torch.bool)
        mask_fb[3] = False
        report["fallback_bf16"] = {
            "dtype": str(got_fb_cpu.dtype),
            "shape": list(got_fb_cpu.shape),
            "matches_ag_out_rs_exact": bool(
                torch.equal(got_fb_cpu, ref_fb_ag_cpu)
                and torch.equal(got_l_fb_cpu, ref_l_fb_ag_cpu)
            ),
            "all_neginf_clean": bool(
                torch.all(got_fb_cpu[3] == 0).item()
                and torch.all(torch.isneginf(got_l_fb_cpu[3])).item()
            ),
            # weight, product, and reduce-scatter sum each round in bf16
            # (up to 3 * 2^-8 < 2^-6 relative to sum_r |w_r * o_r|).
            "vs_f64": _error_stats(
                got_fb_cpu[mask_fb],
                ref_fb[mask_fb.numpy()],
                abs_term_sum=abs_sum_fb[mask_fb.numpy()],
                rel_tol=2.0**-6,
            ),
        }

        # Positive (must-fail) control: roll head blocks so rank d merges the
        # heads meant for rank d-1 and must fail against its own head slice.
        outputs_ctrl, lses_ctrl = _global_partials(lane, CHECK_TOKENS, "float32")
        ref_ctrl_full, _ = _reference(outputs_ctrl, lses_ctrl)
        ref_ctrl = ref_ctrl_full[:, head_slice]
        o_ctrl = torch.roll(outputs_ctrl[dcp_rank], shifts=LOCAL_HEADS, dims=1).to(
            "tpu"
        )
        l_ctrl = torch.roll(lses_ctrl[dcp_rank], shifts=LOCAL_HEADS, dims=1).to("tpu")
        got_ctrl, _ = dcp_comm.cp_lse_packed_a2a(
            o_ctrl, l_ctrl, group, prebuilt_op=prebuilt_op
        )
        got_ctrl_cpu = got_ctrl.cpu()
        mask_ctrl = torch.ones((CHECK_TOKENS,), dtype=torch.bool)
        mask_ctrl[3] = False
        report["control_wrong_rank"] = _error_stats(
            got_ctrl_cpu[mask_ctrl], ref_ctrl[mask_ctrl.numpy()]
        )

    return report


def _run_worker(result_dir: Path) -> None:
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
            init_model_parallel_group,
        )

        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=int(os.environ["LOCAL_RANK"]),
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        from vllm_torchtpu.distributed import dcp

        world_group = get_world_group()
        dcp_ranks = [list(range(i, i + DCP_SIZE)) for i in range(0, world, DCP_SIZE)]
        group = init_model_parallel_group(
            dcp_ranks,
            world_group.local_rank,
            dist.get_backend(world_group.device_group),
            group_name="dcp_gqa_merge_test",
        )
        dcp.get_dcp_group = lambda: group
        result["check"] = _check(rank, group)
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
        for lse_dtype_name in ("float32", "bfloat16"):
            for how in ("eager", "compiled"):
                c = check[f"{lse_dtype_name}/{how}"]
                assert c["dtype"] == "torch.bfloat16", (r["rank"], lse_dtype_name, how)
                assert c["lse_dtype"] == "torch.float32", (
                    r["rank"],
                    lse_dtype_name,
                    how,
                )
                assert c["all_neginf_clean"], (r["rank"], lse_dtype_name, how, c)
                assert c["lse_max_err"] < 1e-4, (r["rank"], lse_dtype_name, how, c)
                assert c["vs_f64"]["within_1ulp"], (r["rank"], lse_dtype_name, how, c)
                assert c["vs_ag_out_rs"]["within_1ulp"], (
                    r["rank"],
                    lse_dtype_name,
                    how,
                    c,
                )
        fb = check["fallback_bf16"]
        assert fb["dtype"] == "torch.bfloat16", (r["rank"], fb)
        assert fb["matches_ag_out_rs_exact"], (r["rank"], fb)
        assert fb["all_neginf_clean"], (r["rank"], fb)
        assert fb["vs_f64"]["within_1ulp"], (r["rank"], fb)
        ctrl = check["control_wrong_rank"]
        assert not ctrl["within_1ulp"], (
            "positive control: misrouted rank partials must fail",
            r["rank"],
            ctrl,
        )


def test_gqa_packed_a2a_merge_on_real_collectives(tmp_path):
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        torchrun_worker_env_in_child,
    )

    result_dir = tmp_path / "dcp_gqa_merge"
    result_dir.mkdir()
    env = torchrun_worker_env_in_child(WORLD_SIZE, tmp_path)
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=env,
        cwd=Path(__file__).resolve().parents[3],
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    results = _results(result_dir, WORLD_SIZE)
    assert completed.returncode == 0 or any("error" in r for r in results), (
        completed.stdout[-12000:]
    )
    assert_merge_results(results)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    args.result_dir.mkdir(parents=True, exist_ok=True)
    if not args.worker:
        raise ValueError("expected --worker")
    _run_worker(args.result_dir)


if __name__ == "__main__":
    _main()
