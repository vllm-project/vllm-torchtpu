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
"""Multi-chip TPU test for TP > 1 FlashNucleus custom op and adapter.

Exercises ``prebuild_for_owner`` (including ``try_build_tp_mesh`` and SPMD
``shard_map`` partition specs), ``flash_nucleus_tp_exact_op``, and
``sample_flash_nucleus`` under ``torch.compile`` on a real TP=4 sharded
``ParallelLMHead``.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[3]
WORLD_SIZE = 4
VOCAB = 2000  # pads to 2048: 4 shards of 512 (last shard has 48 pad tokens)
HIDDEN = 256
ROWS = 8
LAUNCH_TIMEOUT_SECONDS = 480


def _exact_support_mask(
    logits: np.ndarray,
    temperatures: np.ndarray,
    top_k: np.ndarray,
    top_p: np.ndarray,
) -> np.ndarray:
    rows, vocab = logits.shape
    mask = np.zeros((rows, vocab), dtype=bool)
    for b in range(rows):
        if temperatures[b] <= 1e-5:
            mask[b, int(np.argmax(logits[b]))] = True
            continue
        z = logits[b].astype(np.float64) / float(temperatures[b])
        keep = np.isfinite(z)
        k = int(top_k[b])
        if 0 < k < vocab:
            kth = np.partition(z[keep], -k)[-k]
            keep = keep & (z >= kth)
        p = float(top_p[b])
        if p < 1.0:
            z_k = np.where(keep, z, -np.inf)
            z_k = z_k - np.max(z_k)
            probs = np.exp(z_k)
            probs /= np.sum(probs)
            order = np.argsort(-probs, kind="stable")
            cs = np.cumsum(probs[order])
            cut_idx = min(int(np.searchsorted(cs, p, side="left")), len(order) - 1)
            keep = keep & (probs >= probs[order[cut_idx]] - 1e-5)
        mask[b] = keep
    return mask


def _check(rank: int) -> dict:
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import initialize_model_parallel
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from vllm_torchtpu import _patch_vllm_vocab_parallel_embedding
    from vllm_torchtpu.layers.adapter.sample import flash_nucleus as flash_nucleus_ops
    from vllm_torchtpu.runner import flash_nucleus as flash_nucleus_runner

    _patch_vllm_vocab_parallel_embedding()

    gen = torch.Generator().manual_seed(20261201)
    table = (torch.randn(VOCAB, HIDDEN, generator=gen) * 0.4).to(torch.bfloat16)
    hidden = (torch.randn(ROWS, HIDDEN, generator=gen) * 0.4).to(torch.bfloat16)
    # Dedicate column 0 to strong deterministic tokens on rank 2 (ids 1030..1032)
    # so cross-TP monoid merging must include non-zero ranks.
    table[:, 0] = -2.0
    hidden[:, 0] = 0.0
    hidden[:3] = 0.0
    hidden[:3, 0] = 1.0
    table[1030, 0] = 8.0
    table[1031, 0] = 7.0
    table[1032, 0] = 6.0
    # Row 7: uniform logits -> triggers TP exact fallback all-gather.
    hidden[7] = 0.0

    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
        head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.bfloat16)
        processor = LogitsProcessor(VOCAB, soft_cap=30.0)

        class _HeadOwner(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lm_head = head
                self.logits_processor = processor

        owner = _HeadOwner()
        head.weight_loader(head.weight, table)
        owner.to("tpu")

        spec = flash_nucleus_ops.prebuild_for_owner(owner, hidden_dtype=torch.bfloat16)
        out: dict = {
            "rank": rank,
            "tp_size": spec.tp_size,
            "ops_prebuilt": spec.ops_prebuilt,
            "reason": spec.ops_prebuilt_reason,
        }
        if not spec.ops_prebuilt:
            return out

        temps = torch.tensor(
            [[0.0], [0.8], [0.9], [0.8], [1.0], [0.7], [0.9], [1.0]],
            dtype=torch.float32,
        )
        top_k = torch.tensor(
            [[0], [3], [0], [16], [0], [8], [0], [0]], dtype=torch.int32
        )
        top_p = torch.tensor(
            [[1.0], [1.0], [0.95], [0.95], [1.0], [0.9], [0.85], [0.95]],
            dtype=torch.float32,
        )
        u_all = torch.rand(
            (ROWS, flash_nucleus_runner.rng_width(spec)),
            generator=gen,
            dtype=torch.float32,
        )

        ref_raw = (hidden.float() @ table.float().T).to(torch.bfloat16).float()
        ref_logits = (
            (30.0 * torch.tanh(ref_raw / 30.0)).to(torch.bfloat16).float().numpy()
        )
        support = _exact_support_mask(
            ref_logits,
            temps.squeeze(-1).numpy(),
            top_k.squeeze(-1).numpy(),
            top_p.squeeze(-1).numpy(),
        )
        out["ref_greedy_row0"] = int(np.argmax(ref_logits[0]))

        h_tpu = hidden.to("tpu")
        t_tpu = temps.to("tpu")
        k_tpu = top_k.to("tpu")
        p_tpu = top_p.to("tpu")
        u_tpu = u_all.to("tpu")

        for with_gumbel in (False, True):
            key = f"gumbel_{int(with_gumbel)}"
            try:

                @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
                def _compiled(h_in, t_in, k_in, p_in, u_in, _wg=with_gumbel):
                    u_cand, s0, s1 = flash_nucleus_runner.unpack_rng(u_in)
                    return flash_nucleus_ops.sample_flash_nucleus_with_logprobs(
                        owner,
                        spec,
                        h_in,
                        t_in,
                        k_in,
                        p_in,
                        u_cand,
                        s0,
                        s1,
                        with_gumbel=_wg,
                    )

                toks_t, lps_t = _compiled(h_tpu, t_tpu, k_tpu, p_tpu, u_tpu)
                toks = toks_t.cpu().squeeze(-1).tolist()
                lps = lps_t.cpu().squeeze(-1).tolist()
                inv_t = torch.where(temps <= 1e-5, torch.ones_like(temps), 1.0 / temps)
                ref_log_sm = torch.nn.functional.log_softmax(
                    torch.from_numpy(ref_logits) * inv_t, dim=-1
                )
                ref_lps = [float(ref_log_sm[b, tok]) for b, tok in enumerate(toks)]
                max_lp_err = max(abs(a - b) for a, b in zip(lps, ref_lps))
                in_support = [
                    0 <= tok < VOCAB and bool(support[b, tok])
                    for b, tok in enumerate(toks)
                ]
                out[key] = {
                    "tokens": toks,
                    "log_probs": lps,
                    "max_lp_err": max_lp_err,
                    "all_in_support": all(in_support),
                }
            except Exception as exc:  # noqa: BLE001 - reported to parent
                traceback.print_exc()
                out[f"{key}_error"] = repr(exc)

        # Also verify mixed bf16 hidden states + fp32 ParallelLMHead weights on TP=4.
        try:
            table_f32 = (
                torch.randn(VOCAB, HIDDEN, generator=gen, dtype=torch.float32) * 0.4
                + (torch.rand(VOCAB, HIDDEN, generator=gen) - 0.5) * 2e-3
            )
            table_f32[:, 0] = -2.0
            table_f32[1030, 0] = 8.0
            table_f32[1031, 0] = 7.0
            table_f32[1032, 0] = 6.0
            head_f32 = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float32)
            head_f32.weight_loader(head_f32.weight, table_f32)

            class _Fp32Owner(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.lm_head = head_f32
                    self.logits_processor = processor

            owner_f32 = _Fp32Owner().to("tpu")
            spec_f32 = flash_nucleus_ops.prebuild_for_owner(
                owner_f32, hidden_dtype=torch.bfloat16
            )
            assert spec_f32.ops_prebuilt and spec_f32.keep_fp32_logits

            @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
            def _compiled_f32(h_in, t_in, k_in, p_in, u_in):
                u_cand, s0, s1 = flash_nucleus_runner.unpack_rng(u_in)
                return flash_nucleus_ops.sample_flash_nucleus_with_logprobs(
                    owner_f32,
                    spec_f32,
                    h_in,
                    t_in,
                    k_in,
                    p_in,
                    u_cand,
                    s0,
                    s1,
                    with_gumbel=True,
                )

            toks_f32_t, lps_f32_t = _compiled_f32(h_tpu, t_tpu, k_tpu, p_tpu, u_tpu)
            toks_f32 = toks_f32_t.cpu().squeeze(-1).tolist()
            lps_f32 = lps_f32_t.cpu().squeeze(-1).tolist()
            ref_raw_f32 = hidden.float() @ table_f32.T
            ref_logits_f32 = 30.0 * torch.tanh(ref_raw_f32 / 30.0)
            inv_t = torch.where(temps <= 1e-5, torch.ones_like(temps), 1.0 / temps)
            ref_lsm_f32 = torch.nn.functional.log_softmax(
                ref_logits_f32 * inv_t, dim=-1
            )
            ref_lps_f32 = [float(ref_lsm_f32[b, tok]) for b, tok in enumerate(toks_f32)]
            sup_f32 = _exact_support_mask(
                ref_logits_f32.numpy(),
                temps.squeeze(-1).numpy(),
                top_k.squeeze(-1).numpy(),
                top_p.squeeze(-1).numpy(),
            )
            out["fp32_head"] = {
                "tokens": toks_f32,
                "log_probs": lps_f32,
                "max_lp_err": max(abs(a - b) for a, b in zip(lps_f32, ref_lps_f32)),
                "all_in_support": all(
                    0 <= tok < VOCAB and bool(sup_f32[b, tok])
                    for b, tok in enumerate(toks_f32)
                ),
            }
        except Exception as exc:  # noqa: BLE001 - reported to parent
            traceback.print_exc()
            out["fp32_head_error"] = repr(exc)
        return out


def test_flash_nucleus_tp_multichip_compiled(tmp_path):
    result_dir = tmp_path / "flash_nucleus_tp"
    result_dir.mkdir()
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    env = torchrun_worker_env(WORLD_SIZE)
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=WORLD_SIZE,
        env=env,
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(result_dir, WORLD_SIZE, completed)
    rank0 = results[0]["check"]
    assert rank0["tp_size"] == WORLD_SIZE
    assert rank0["ops_prebuilt"], rank0
    for key in ("gumbel_0", "gumbel_1", "fp32_head"):
        for r in results:
            chk = r["check"]
            assert f"{key}_error" not in chk, (r["rank"], chk)
            assert chk[key]["all_in_support"], (r["rank"], key, chk[key])
            assert chk[key]["max_lp_err"] < 1e-4, (r["rank"], key, chk[key])
            assert chk[key]["tokens"][0] == rank0["ref_greedy_row0"]
            assert chk[key]["tokens"] == rank0[key]["tokens"]
            np.testing.assert_allclose(
                chk[key]["log_probs"], rank0[key]["log_probs"], atol=1e-5
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(REPO_ROOT))
        from tests.distributed.tpu_test_utils import run_torchrun_worker

        run_torchrun_worker(args.result_dir, _check)
