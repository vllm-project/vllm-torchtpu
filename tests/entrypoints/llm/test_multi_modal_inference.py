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
"""End-to-end tests for vLLM multi-modal LLM generation API on TPU.

This module tests multimodal vision-language model inference using Qwen2.5-VL
and Qwen3-VL, verifying that the MMEncoderManager (cudagraph_mm_encoder) compiles
and executes the vision encoder forward correctly on TPU. Qwen3-VL also serves its
encoder outputs as row handles (`runner.mm_encoder_rows`) and merges its deepstack.

Run with:
    pytest tests/entrypoints/llm/test_multi_modal_inference.py -v
"""

from __future__ import annotations

import difflib
import functools
import multiprocessing
import os
import queue as queue_lib
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pytest
from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.multimodal.image import convert_image_mode

from vllm_torchtpu import tpu_info

pytestmark = pytest.mark.tpu_test

QWEN2_5_VL = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN3_VL = "Qwen/Qwen3-VL-2B-Instruct"
MAX_MODEL_LEN = 4096
# Worker results arrive over a queue; a child that dies hard never sends one.
WORKER_TIMEOUT_S = 1100

# Known-good partial text outputs for the cherry-blossom image, per model.
EXPECTED_TEXTS = {
    QWEN2_5_VL: (
        "The image depicts a tall, cylindrical tower with a lattice-like structure, "
        "surrounded by cherry blossom trees in full bloom. The cherry blossoms are "
        "in various stages of opening, with pink petals covering the branches. The "
        "sky is clear and blue, providing a vibrant backdrop to the scene. The tower "
        "appears to be a significant landmark",
        "The image depicts a stunning view of the Tokyo Skytree, a tall broadcasting "
        "tower located in the Odaiba district of Tokyo, Japan. The skytree is "
        "surrounded by cherry blossom trees in full bloom, creating a picturesque and "
        "vibrant scene. The cherry blossoms are in various stages of bloom, with some "
        "branches densely covered",
    ),
    QWEN3_VL: (
        "Based on the image provided, here is a detailed description of its "
        "content:\n\nThe image captures a vibrant and picturesque scene of a city "
        "landmark, the **Tokyo Skytree**, viewed through a foreground of blooming "
        "cherry blossoms. The photograph is taken from a low angle, looking up "
        "through the branches of a cherry tree",
        "Based on the image provided, here is a detailed description of its "
        "content:\n\nThe image captures a vibrant and picturesque scene of a famous "
        "landmark in Japan, viewed through the delicate branches of a cherry blossom "
        "tree in full bloom. The photograph is taken from a low angle, looking up "
        "through the pink blossoms, which creates a",
        # In-graph RoPE (default on): cos/sin differ from the table by <=1 bf16
        # ULP, which shifts greedy wording mid-sentence.
        "Based on the image provided, here is a detailed description of its "
        "content:\n\nThe image captures a vibrant and picturesque scene of a "
        "cityscape, focusing on a prominent tower viewed through a foreground of "
        "blooming cherry blossoms.\n\n-   **Main Subject:** The central focus is a "
        "tall, modern tower, which is the Tokyo",
    ),
}


def _get_tensor_parallel_size() -> int:
    tpu_type = tpu_info.get_tpu_type() or ""
    if tpu_type.startswith("tpu7x") or os.environ.get("TPU_VERSION") == "tpu7x":
        return 2
    return 1


def _build_qwen_vl_prompt(question: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        f"{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@dataclass(frozen=True)
class BatchOutcome:
    """Result or captured traceback for one generation batch inside a worker."""

    texts: list[str] | None = None
    error: str | None = None

    def unwrap(self, label: str) -> list[str]:
        if self.error is not None:
            pytest.fail(f"{label} failed in multimodal worker:\n{self.error}")
        assert self.texts is not None
        return self.texts


# The batches' outcomes, and whether each rank's encoder outputs were row handles.
EngineOutcome = tuple[list[BatchOutcome], set[bool]]


def _row_handles(self) -> bool:
    manager = self.model_runner.encoder_cudagraph_manager
    return manager is not None and manager.row_handles


def _run_mm_generation_worker(
    model: str,
    batches: list[tuple[list[str], list, int]],
    cudagraph_mm_encoder: bool,
    max_num_seqs: int,
    queue: multiprocessing.Queue,
) -> None:
    """Instantiate LLM and execute multi-modal batches in a child process."""
    try:
        os.environ["SKIP_JAX_PRECOMPILE"] = "1"
        os.environ["VLLM_XLA_CHECK_RECOMPILATION"] = "0"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        # `_row_handles` reaches the workers through collective_rpc.
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

        tp_size = _get_tensor_parallel_size()

        compilation_config: dict = {
            "cudagraph_mm_encoder": cudagraph_mm_encoder,
            "cudagraph_capture_sizes": [],
        }

        # One cherry_blossom image at longest_edge=1003520 is <=1280 vision
        # tokens + ~25 prompt tokens + 64 output tokens (~1369 total), so a
        # single-sequence run fits in the 2048 bucket and never reaches 4096.
        # A 2-sequence batch needs ~2610 prefill tokens and caps at 4096.
        # Keep max_model_len=4096 across both modes so RPA tuned block sizes
        # (keyed on max_model_len) stay identical between eager and compiled.
        max_tokens_budget = 2048 if max_num_seqs == 1 else MAX_MODEL_LEN

        llm = LLM(
            model=model,
            max_model_len=MAX_MODEL_LEN,
            max_num_batched_tokens=max_tokens_budget,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=0.5,
            max_num_seqs=max_num_seqs,
            compilation_config=compilation_config,
            mm_processor_kwargs={
                "size": {"longest_edge": 1003520, "shortest_edge": 3136},
                "fps": 1,
            },
            limit_mm_per_prompt={"image": 1},
            enforce_eager=False,
            disable_log_stats=True,
        )

        all_results: list[BatchOutcome] = []
        for idx, (prompts, images, max_tokens) in enumerate(batches):
            try:
                sampling_params = SamplingParams(
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                # Tag each image item with a distinct multi_modal_uuids key so every
                # item within and across batches runs through the vision encoder
                # instead of deduplicating or reusing cached embeddings.
                if len(prompts) == 1:
                    inputs: dict | list[dict] = {
                        "prompt": prompts[0],
                        "multi_modal_data": {"image": images[0]},
                        "multi_modal_uuids": {"image": f"batch-{idx}-0"},
                    }
                else:
                    inputs = [
                        {
                            "prompt": p,
                            "multi_modal_data": {"image": img},
                            "multi_modal_uuids": {"image": f"batch-{idx}-{j}"},
                        }
                        for j, (p, img) in enumerate(zip(prompts, images))
                    ]

                outputs = llm.generate(inputs, sampling_params=sampling_params)
                all_results.append(
                    BatchOutcome(texts=[o.outputs[0].text.strip() for o in outputs])
                )
            except Exception:
                all_results.append(BatchOutcome(error=traceback.format_exc()))

        row_handles = set(llm.llm_engine.collective_rpc(_row_handles))
        queue.put(("SUCCESS", (all_results, row_handles)))
    except Exception:
        queue.put(("ERROR", traceback.format_exc()))


def run_mm_batches_in_isolated_process(
    model: str,
    batches: list[tuple[list[str], list, int]],
    cudagraph_mm_encoder: bool = True,
    max_num_seqs: int = 1,
) -> EngineOutcome:
    """Runs one or more generation batches in an isolated OS process."""
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    p = ctx.Process(
        target=_run_mm_generation_worker,
        args=(model, batches, cudagraph_mm_encoder, max_num_seqs, queue),
    )
    p.start()
    try:
        # Drain before join: a child blocks on exit until its queued payload
        # has been read.
        status, result = queue.get(timeout=WORKER_TIMEOUT_S)
    except queue_lib.Empty:
        p.kill()
        p.join()
        raise RuntimeError(
            f"Isolated multimodal worker (cudagraph_mm_encoder={cudagraph_mm_encoder}) "
            f"sent no result within {WORKER_TIMEOUT_S}s; exit code {p.exitcode}."
        ) from None
    p.join()
    if status == "ERROR":
        raise RuntimeError(f"Isolated multimodal worker failed:\n{result}")
    return result


def run_mm_generation_in_isolated_process(
    model: str,
    prompts: list[str],
    images: list,
    cudagraph_mm_encoder: bool = True,
    max_tokens: int = 64,
    max_num_seqs: int = 1,
) -> list[str]:
    """Runs generation in an isolated OS process to ensure clean device cleanup."""
    [outcome], _ = run_mm_batches_in_isolated_process(
        model,
        batches=[(prompts, images, max_tokens)],
        cudagraph_mm_encoder=cudagraph_mm_encoder,
        max_num_seqs=max_num_seqs,
    )
    return outcome.unwrap(
        f"Multimodal generation (cudagraph_mm_encoder={cudagraph_mm_encoder})"
    )


@pytest.fixture(scope="module")
def compiled_mm_encoder_outputs() -> Callable[[str], EngineOutcome]:
    """Runs a model's single-image and batched-image checks in one compiled
    encoder boot, once per model."""
    image = convert_image_mode(ImageAsset("cherry_blossom").pil_image, "RGB")
    single_prompt = _build_qwen_vl_prompt("What is the content of this image?")
    batch_questions = [
        "What is the content of this image?",
        "Describe the colors and scenery in this image.",
    ]
    batch_prompts = [_build_qwen_vl_prompt(q) for q in batch_questions]

    @functools.cache
    def run(model: str) -> EngineOutcome:
        return run_mm_batches_in_isolated_process(
            model,
            batches=[
                ([single_prompt], [image], 64),
                (batch_prompts, [image, image], 32),
            ],
            cudagraph_mm_encoder=True,
            max_num_seqs=2,
        )

    return run


def _assert_describes_image(
    model: str,
    generated_text: str,
    expected_texts: Sequence[str],
    cudagraph_mm_encoder: bool,
) -> None:
    similarity_score = max(
        difflib.SequenceMatcher(None, generated_text, expected, autojunk=False).ratio()
        for expected in expected_texts
    )
    assert similarity_score >= 0.85, (
        f"Multi-modal text similarity too low ({similarity_score:.2f}) "
        f"with {model}, cudagraph_mm_encoder={cudagraph_mm_encoder}.\n"
        f"Expected one of: {expected_texts}\n"
        f"Actual: {generated_text}"
    )


@pytest.mark.timeout(1200)
# Qwen3-VL runs compiled only: its row handles need the encoder manager.
@pytest.mark.parametrize(
    ("model", "cudagraph_mm_encoder"),
    [(QWEN2_5_VL, True), (QWEN2_5_VL, False), (QWEN3_VL, True)],
)
def test_multi_modal_inference(
    model: str,
    cudagraph_mm_encoder: bool,
    request: pytest.FixtureRequest,
):
    """Verifies that multi-modal inference accurately describes an image."""
    if cudagraph_mm_encoder:
        outputs = request.getfixturevalue("compiled_mm_encoder_outputs")
        (single_outcome, _), row_handles = outputs(model)
        assert row_handles == {model == QWEN3_VL}
        generated_texts = single_outcome.unwrap(
            "Single-image generation (cudagraph_mm_encoder=True)"
        )
    else:
        image = convert_image_mode(ImageAsset("cherry_blossom").pil_image, "RGB")
        prompt = _build_qwen_vl_prompt("What is the content of this image?")
        generated_texts = run_mm_generation_in_isolated_process(
            model,
            prompts=[prompt],
            images=[image],
            cudagraph_mm_encoder=False,
            max_tokens=64,
            max_num_seqs=1,
        )

    _assert_describes_image(
        model, generated_texts[0], EXPECTED_TEXTS[model], cudagraph_mm_encoder
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("model", [QWEN2_5_VL, QWEN3_VL])
def test_multi_modal_batch_inference_with_mm_encoder_manager(
    model: str,
    compiled_mm_encoder_outputs: Callable[[str], EngineOutcome],
):
    """Verifies batch multi-modal inference with MMEncoderManager."""
    (_, batch_outcome), _ = compiled_mm_encoder_outputs(model)
    generated_texts = batch_outcome.unwrap(
        "Batched-image generation (cudagraph_mm_encoder=True)"
    )

    assert len(generated_texts) == 2
    for text in generated_texts:
        assert len(text) > 0, "Generated batch response should not be empty."
    # The first request asks the single-image question, in fewer tokens. The batch
    # is the only TPU run that gathers rows from two encoder outputs.
    first = generated_texts[0]
    _assert_describes_image(
        model, first, [text[: len(first)] for text in EXPECTED_TEXTS[model]], True
    )
