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
"""`distributed.sequence_parallel` against TP linears (TP=8, one host).

On real TPU ranks with real TP linears (the TPU linear method's flipped
weights) and all-to-alls, the linears `replace_linears` puts on the exchange,
run on a rank's rows: the attention column projection is the TP projection of
all rows, the attention row projection of every rank's head group is the
rank's rows of the TP one, and a merged gate-up, SiLU and down projection with
biases is the rank's rows of the TP MLP. A linear the exchange does not
support (its layout, a quantized or skip_bias_add one, a non-TP one) is
rejected.

Run on one host (4 chips x 2 cores = 8 ranks).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[2]

WORLD_SIZE = 8
TOKENS = 1024
HIDDEN = 256
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 32
INTERMEDIATE = 512
# Under the per-PR multichip lane's pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


def _check(rank: int) -> dict:
    import torch
    from torch import nn
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import initialize_model_parallel
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
    )

    import vllm_torchtpu.layers  # noqa: F401 - registers TpuRowParallelLinear
    from vllm_torchtpu.distributed import sequence_parallel as sp
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedConfig,
    )

    class Attention(nn.Module):
        pass

    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
        model, attn, mlp = nn.Module(), Attention(), nn.Module()
        model.attn, model.mlp = attn, mlp
        # The serving config: without one a linear keeps upstream's method.
        tpu = {"quant_config": VllmUnquantizedConfig()}
        attn.qkv = QKVParallelLinear(
            HIDDEN, HEAD_DIM, HEADS, KV_HEADS, bias=False, **tpu
        )
        attn.o = RowParallelLinear(HEADS * HEAD_DIM, HIDDEN, bias=False, **tpu)
        mlp.gate_up = MergedColumnParallelLinear(
            HIDDEN, [INTERMEDIATE] * 2, bias=True, **tpu
        )
        mlp.down = RowParallelLinear(INTERMEDIATE, HIDDEN, bias=True, **tpu)
        gen = torch.Generator().manual_seed(rank)  # Each rank's own shards.
        for name, param in model.named_parameters():
            # A row-parallel bias is whole, the same on every rank.
            seeded = (
                torch.Generator().manual_seed(7) if name == "mlp.down.bias" else gen
            )
            param.data.copy_(torch.randn(param.shape, generator=seeded) / 16)
        model.to(torch.bfloat16).to("tpu")
        for linear in (attn.qkv, attn.o, mlp.gate_up, mlp.down):
            assert linear.quant_method is not None
            linear.quant_method.process_weights_after_loading(linear)
            assert getattr(linear, WEIGHT_FLIPPED_ATTR, False)

        gen = torch.Generator().manual_seed(12345)  # The same rows on every rank.
        x = torch.randn(TOKENS, HIDDEN, generator=gen).to(torch.bfloat16).to("tpu")
        # Each rank's own head group of all rows, so a head group paired with
        # another rank's o-projection shard is off.
        heads = torch.randn(
            TOKENS,
            HEADS // WORLD_SIZE * HEAD_DIM,
            generator=torch.Generator().manual_seed(1000 + rank),
        )
        heads = heads.to(torch.bfloat16).to("tpu")
        act = SiluAndMul()

        def run_mlp(rows):
            return mlp.down(act(mlp.gate_up(rows)[0]))[0]

        want = {"column": attn.qkv(x)[0], "row": attn.o(heads)[0], "mlp": run_mlp(x)}
        exchange = sp.replace_linears(model, Attention)
        # Each is rejected, by its own guard, before it gathers a replica.
        layout = "are not supported"
        for cls, kwargs, message in (
            (ColumnParallelLinear, {"gather_output": True}, layout),
            (RowParallelLinear, {"input_is_parallel": False}, layout),
            # Upstream refuses a bias without the reduction.
            (RowParallelLinear, {"bias": False, "reduce_results": False}, layout),
            (ColumnParallelLinear, {"disable_tp": True}, "split over"),
            (ColumnParallelLinear, {"quant_config": VllmFp8Config()}, "unquantized"),
            (ColumnParallelLinear, {"skip_bias_add": True}, "skip_bias_add"),
            (ReplicatedLinear, {}, "not a TP-parallel linear"),
        ):
            unsupported = cls(HIDDEN, HIDDEN, **{**tpu, **kwargs})
            with pytest.raises(ValueError, match=message):
                sp.SequenceParallelLinear(unsupported, exchange, heads=False)

        def own_rows(t: torch.Tensor) -> torch.Tensor:
            return dense_sequence_parallel.slice_token_shard(
                t, TOKENS, exchange.rank, WORLD_SIZE
            )

        got = {
            "column": exchange.run(attn.qkv, own_rows(x))[0],
            "row": exchange.run(attn.o, heads)[0],
            "mlp": exchange.run(run_mlp, own_rows(x)),
        }
        want["row"], want["mlp"] = own_rows(want["row"]), own_rows(want["mlp"])
        out: dict = {}
        for name in want:
            g, w = got[name].cpu().float(), want[name].cpu().float()
            out[name] = {
                "shape": [list(g.shape), list(w.shape)],
                # A row or head out of place is O(1) off.
                "rel_max_err": float((g - w).abs().max() / w.abs().max()),
            }
        return out


def test_sequence_parallel_projections_match_tp(tmp_path) -> None:
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        tmp_path,
        world_size=WORLD_SIZE,
        env=torchrun_worker_env(WORLD_SIZE),
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    for r in read_worker_results(tmp_path, WORLD_SIZE, completed):
        for name in ("column", "row", "mlp"):
            case = r["check"][name]
            assert case["shape"][0] == case["shape"][1], (r["rank"], name, case)
            # A row projection rounds its full-K sum once; TP adds rounded
            # per-rank partials.
            assert case["rel_max_err"] <= 1e-2, (r["rank"], name, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(REPO_ROOT))
        from tests.distributed.tpu_test_utils import run_torchrun_worker

        run_torchrun_worker(args.result_dir, _check)
