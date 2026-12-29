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
"""Qwen3-VL sequence-parallel prefill against the TP backbone (TP=8, one host).

Runs `sequence_parallel_prefill._backbone_forward` on real TPU ranks over
vLLM's `Qwen3LLMModel.forward`, after `install` replaced the real TP
linears by sequence-parallel ones, against the same layers before: a 1024-token
bucket takes the sequence-parallel side (eager, compiled and by input ids), a
64-token one the TP side. Attention is a deterministic stand-in that mixes
rows, so a row or head out of place shows. The sequence-parallel vision tower
runs against upstream's TP tower, built from a small vision config.

Run on one host (4 chips x 2 cores = 8 ranks).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[3]

WORLD_SIZE = 8
HIDDEN = 256
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 32
INTERMEDIATE = 512
NUM_LAYERS = 2
# 1024 // 8 == 128 == dense_sequence_parallel.MIN_TOKENS_PER_RANK.
SP_TOKENS = 1024
TP_TOKENS = 64
# 18 x 22 = 396 patches: not a multiple of TP x the 2 x 2 merge unit.
VISION_GRID = [[1, 18, 22]]
PATCHES = 18 * 22
BUDGET_ROWS = 512
# Under the per-PR multichip lane's pytest --timeout=600.
LAUNCH_TIMEOUT_SECONDS = 480


def _attention(q, k, v):
    """Each row reads the running mean of the rows before it, per head."""
    import torch

    steps = torch.arange(1, v.shape[0] + 1, device=v.device, dtype=torch.float32)
    mean = (torch.cumsum(v.float(), 0) / steps[:, None]).to(v.dtype)
    return torch.tanh(q) + 0.05 * (k * mean).repeat(1, q.shape[-1] // k.shape[-1])


def _build_layer(rank: int, layer_idx: int):
    import torch
    import torch.nn as nn
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.models.qwen3 import (
        Qwen3Attention,
        Qwen3DecoderLayer,
        Qwen3MLP,
    )

    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedConfig,
    )

    # The serving config: without one a linear keeps upstream's method.
    tpu = {"quant_config": VllmUnquantizedConfig()}
    attn = Qwen3Attention.__new__(Qwen3Attention)
    nn.Module.__init__(attn)
    attn.head_dim = HEAD_DIM
    attn.q_size = HEADS // WORLD_SIZE * HEAD_DIM
    attn.kv_size = KV_HEADS // WORLD_SIZE * HEAD_DIM
    attn.qkv_proj = QKVParallelLinear(
        HIDDEN, HEAD_DIM, HEADS, KV_HEADS, bias=False, **tpu
    )
    attn.o_proj = RowParallelLinear(HEADS * HEAD_DIM, HIDDEN, bias=False, **tpu)
    attn.qk_norm = True
    attn.q_norm, attn.k_norm = RMSNorm(HEAD_DIM), RMSNorm(HEAD_DIM)
    # M-RoPE positions are [3, tokens]; any position-dependent map will do.
    attn.rotary_emb = lambda positions, q, k: (
        q + 1e-3 * positions[0, :, None].to(q.dtype),
        k - 1e-3 * positions[1, :, None].to(k.dtype),
    )
    attn.attn = _attention
    layer = Qwen3DecoderLayer.__new__(Qwen3DecoderLayer)
    nn.Module.__init__(layer)
    layer.self_attn = attn
    layer.mlp = mlp = Qwen3MLP(HIDDEN, INTERMEDIATE, "silu", **tpu)
    layer.input_layernorm, layer.post_attention_layernorm = (
        RMSNorm(HIDDEN),
        RMSNorm(HIDDEN),
    )
    # Each rank's own linear shards, and the norms replicated as vLLM loads
    # them: a rank normalizes its rows for every rank's shard.
    shards = torch.Generator().manual_seed(1000 * layer_idx + rank)
    norms = torch.Generator().manual_seed(1000 * layer_idx)
    for name, param in layer.named_parameters():
        norm = "norm" in name
        noise = torch.randn(param.shape, generator=norms if norm else shards)
        param.data.copy_(1 + 0.1 * noise if norm else noise / 16)
    layer.to(torch.bfloat16).to("tpu")
    for proj in (attn.qkv_proj, attn.o_proj, mlp.gate_up_proj, mlp.down_proj):
        assert proj.quant_method is not None
        proj.quant_method.process_weights_after_loading(proj)
        assert getattr(proj, WEIGHT_FLIPPED_ATTR, False)
    return layer


def _check(rank: int) -> dict:
    import torch
    import torch.nn as nn
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import initialize_model_parallel
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.models.qwen3_vl import Qwen3LLMModel
    from vllm.sequence import IntermediateTensors

    import vllm_torchtpu.layers  # noqa: F401 - registers TpuRowParallelLinear
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.models.qwen3_vl import sequence_parallel_prefill as spp

    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
        # Upstream's backbone class, which `install` looks for.
        backbone = Qwen3LLMModel.__new__(Qwen3LLMModel)
        nn.Module.__init__(backbone)
        backbone.layers = nn.ModuleList(
            _build_layer(rank, i) for i in range(NUM_LAYERS)
        )
        backbone.norm = RMSNorm(HIDDEN).to(torch.bfloat16).to("tpu")
        gen = torch.Generator().manual_seed(12345)  # The same inputs on every rank.
        table = torch.randn(SP_TOKENS, HIDDEN, generator=gen).to(torch.bfloat16)
        backbone.embed_tokens = nn.Embedding.from_pretrained(table).to("tpu")

        # What upstream's forward reads on one pipeline stage.
        backbone.start_layer, backbone.end_layer = 0, NUM_LAYERS
        backbone.aux_hidden_state_layers = ()
        # The forward the patch wraps in serving, unpatched.
        spp._UPSTREAM_FORWARD = Qwen3LLMModel.forward

        def forward(input_ids, positions, embeds, deepstack):
            return spp._backbone_forward(
                backbone, input_ids, positions, None, embeds, deepstack
            )

        # As the runner serves: no autograd.
        with torch.inference_mode():
            cases = {}
            for name, tokens in (("sp", SP_TOKENS), ("tp", TP_TOKENS)):
                embeds = torch.randn(tokens, HIDDEN, generator=gen).to(torch.bfloat16)
                args = (
                    None,
                    torch.arange(tokens, dtype=torch.int32).expand(3, -1).to("tpu"),
                    embeds.to("tpu"),
                    IntermediateTensors(
                        {"deepstack_input_embeds_0": (0.1 * embeds).flip(0).to("tpu")}
                    ),
                )
                # Not installed yet: upstream's forward.
                cases[name] = (args, forward(*args).cpu().float())
            # A text-only prompt: input ids and no deepstack embeds.
            args = (torch.arange(SP_TOKENS).to("tpu"), cases["sp"][0][1], None, None)
            cases["ids"] = (args, forward(*args).cpu().float())

            # The served model: the backbone and a TP linear outside it.
            outside = RowParallelLinear(HIDDEN, HIDDEN, bias=False)
            model = nn.ModuleDict({"language_model": backbone, "outside": outside})
            spp.install(model)
            assert model["outside"] is outside
            exchange = backbone.sequence_parallel
            # The side a call took (when traced, a compiled one): both match `want`.
            sp_runs, run = [], exchange.run
            exchange.run = lambda *args, **kw: sp_runs.append(1) or run(*args, **kw)

            def check(fn, args, want) -> dict:
                sp_runs.clear()
                return {**_compare(fn(*args), want), "sp_ran": bool(sp_runs)}

            compiled = torch.compile(
                forward, backend="tpu", fullgraph=True, dynamic=False
            )
            out: dict = {}
            for name, case in cases.items():
                out[f"eager/{name}"] = check(forward, *case)
            # A token-count branch takes its bucket's side only in a warmup.
            with shape_variants.warmup():
                out["compiled/sp"] = check(compiled, *cases["sp"])
        out.update(_vision_cases(rank))
        return out


def _compare(got, want) -> dict:
    import torch

    got = got.cpu().float()
    return {
        "shape": list(got.shape),
        "max_abs_err": float((got - want).abs().max()),
        "rel_mean_err": float((got - want).abs().mean() / want.abs().max()),
        "cosine_sim": float(
            torch.nn.functional.cosine_similarity(
                got.reshape(1, -1), want.reshape(1, -1)
            )
        ),
    }


def _vision_cases(rank: int) -> dict:
    """The tower on PATCHES rows, not a multiple of TP x the merge unit,
    against upstream's TP tower, eager and compiled."""
    import zlib

    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLVisionConfig,
    )
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    from vllm_torchtpu.models.qwen3_vl import sequence_parallel_vision as spv

    config = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=512,
        intermediate_size=1024,
        num_heads=8,
        out_hidden_size=256,
        num_position_embeddings=256,
        deepstack_visual_indexes=[0],
    )
    tower = Qwen3_VisionTransformer(config, prefix="visual")
    for module_name, module in tower.named_modules():
        for name, param in module.named_parameters(recurse=False):
            # TP shards differ per rank; everything else is the same on all.
            sharded = isinstance(module, ColumnParallelLinear) or (
                isinstance(module, RowParallelLinear) and name == "weight"
            )
            seed = zlib.crc32(f"{module_name}.{name}".encode()) + rank * sharded
            noise = torch.randn(
                param.shape, generator=torch.Generator().manual_seed(seed)
            )
            fan_in = param[0].numel() if param.dim() > 1 else 1
            param.data.copy_(
                1 + 0.1 * noise if "norm" in module_name else noise / fan_in**0.5
            )
    tower.to(torch.bfloat16).to("tpu")
    for module in tower.modules():
        if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
            assert module.quant_method is not None
            module.quant_method.process_weights_after_loading(module)

    # As the encoder manager runs it: no autograd, which the Pallas vision
    # attention has no formula for.
    with torch.inference_mode():
        pixels = torch.randn(
            PATCHES, 3 * 2 * 16 * 16, generator=torch.Generator().manual_seed(7)
        )
        pixels = pixels.to(torch.bfloat16).to("tpu")
        want = tower(pixels, VISION_GRID).cpu().float()
        spv._UPSTREAM_FORWARD = Qwen3_VisionTransformer.forward
        spv.install(tower)
        exchange = tower.sequence_parallel.exchange
        sp_runs, run = [], exchange.run
        exchange.run = lambda *args, **kw: sp_runs.append(1) or run(*args, **kw)

        def check(fn, *args, rows=None) -> dict:
            # The output as returned, but for a budget feed's padding rows.
            sp_runs.clear()
            got = _compare(fn(*args)[:rows], want)
            return {**got, "sp_ran": bool(sp_runs)}

        # Compiled as the encoder manager compiles and feeds a budget: whole
        # graph, rows padded to the budget's (zero padding rows), `cu_seqlens`
        # padded by repeating its last entry.
        budget = tower.prepare_encoder_metadata(VISION_GRID, max_batch_size=2)
        for key in ("pos_embeds", "rotary_pos_emb_cos", "rotary_pos_emb_sin"):
            budget[key] = F.pad(budget[key], (0, 0, 0, BUDGET_ROWS - PATCHES))
        compiled = torch.compile(
            lambda x: spv._tower_forward(
                tower, x, VISION_GRID, encoder_metadata=budget
            ),
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )
        return {
            "eager/vision": check(spv._tower_forward, tower, pixels, VISION_GRID),
            "compiled/vision": check(
                compiled,
                F.pad(pixels, (0, 0, 0, BUDGET_ROWS - PATCHES)),
                rows=PATCHES // 4,
            ),
        }


def test_qwen3_vl_sequence_parallel_prefill_matches_tp(tmp_path) -> None:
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
        check = r["check"]
        # The small bucket runs the TP linears themselves.
        assert check["eager/tp"]["max_abs_err"] == 0.0, (r["rank"], check)
        assert not check["eager/tp"]["sp_ran"], (r["rank"], check)
        # Only the row-parallel sums round differently: TP adds rounded
        # per-rank partials, sequence parallelism rounds the full-K sum once.
        sp, vision = [SP_TOKENS, HIDDEN], [PATCHES // 4, 2 * 256]
        for name, shape in (
            ("eager/sp", sp),
            ("eager/ids", sp),
            ("compiled/sp", sp),
            ("eager/vision", vision),
            ("compiled/vision", vision),
        ):
            case = check[name]
            assert case["shape"] == shape, (r["rank"], name, case)
            assert case["sp_ran"], (r["rank"], name, case)
            assert case["cosine_sim"] >= 0.999, (r["rank"], name, case)
            assert case["rel_mean_err"] <= 0.01, (r["rank"], name, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(REPO_ROOT))
        from tests.distributed.tpu_test_utils import run_torchrun_worker

        run_torchrun_worker(args.result_dir, _check)
