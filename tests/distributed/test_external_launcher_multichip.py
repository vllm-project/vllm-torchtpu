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
"""End-to-end torchrun external_launcher DP=2 generation test on real TPUs."""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[2]
WORLD_SIZE = 8
DP_SIZE = 2
TP_SIZE = 4
LAUNCH_TIMEOUT_SECONDS = 480


def _ensure_tiny_model(model_dir: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    cfg.save_pretrained(model_dir)
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, 256):
        vocab[f"tok{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    ).save_pretrained(model_dir)


def _run_worker(result_dir: Path) -> None:
    rank = int(os.environ["RANK"])
    result: dict[str, object] = {"rank": rank}
    try:
        model_dir = result_dir / "tiny_model"
        ready_marker = model_dir / "ready"
        if rank == 0:
            _ensure_tiny_model(model_dir)
            ready_marker.write_text("ok")
        else:
            deadline = time.monotonic() + 30.0
            while not ready_marker.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for rank 0 model setup")
                time.sleep(0.05)

        from vllm import LLM, SamplingParams

        dp_rank = rank // TP_SIZE
        llm = LLM(
            model=str(model_dir),
            load_format="dummy",
            dtype="bfloat16",
            tensor_parallel_size=TP_SIZE,
            data_parallel_size=DP_SIZE,
            distributed_executor_backend="external_launcher",
            max_model_len=256,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            gpu_memory_utilization=0.3,
        )
        if dp_rank == 0:
            prompts = ["tok3 tok4 tok5"]
            sampling_params = SamplingParams(
                temperature=0.0, max_tokens=4, ignore_eos=True
            )
        else:
            prompts = ["tok10 tok11 tok12 tok13 tok14 tok15", "tok20 tok21"]
            sampling_params = SamplingParams(
                temperature=0.0, max_tokens=8, ignore_eos=True
            )

        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        result["dp_rank"] = dp_rank
        result["token_ids"] = [list(out.outputs[0].token_ids) for out in outputs]
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        (result_dir / f"rank_{rank}.json").write_text(json.dumps(result))

    if "error" in result:
        raise SystemExit(1)


def test_external_launcher_dp2_generates_distinct_prompts(tmp_path: Path) -> None:
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )

    env = torchrun_worker_env(WORLD_SIZE)
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        tmp_path,
        world_size=WORLD_SIZE,
        env=env,
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(tmp_path, WORLD_SIZE, completed)
    assert completed.returncode == 0, completed.stdout[-4000:]

    dp0 = [r for r in results if r["dp_rank"] == 0]
    dp1 = [r for r in results if r["dp_rank"] == 1]
    assert len(dp0) == TP_SIZE and len(dp1) == TP_SIZE
    assert all(len(r["token_ids"]) == 1 and len(r["token_ids"][0]) == 4 for r in dp0)
    assert all(
        len(r["token_ids"]) == 2
        and len(r["token_ids"][0]) == 8
        and len(r["token_ids"][1]) == 8
        for r in dp1
    )
    assert len({json.dumps(r["token_ids"]) for r in dp0}) == 1
    assert len({json.dumps(r["token_ids"]) for r in dp1}) == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        _run_worker(args.result_dir)
        sys.exit(0)
