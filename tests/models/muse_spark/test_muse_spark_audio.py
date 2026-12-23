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
"""Bucketed waveform encoding and its warmup for the Muse Spark audio tower."""

import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.models.muse_spark.common import audio as upstream_audio

from vllm_torchtpu.math_utils import next_power_of_2
from vllm_torchtpu.models.muse_spark.audio import (
    AutoEncoder,
    audio_bucket_tokens,
    max_batch_rows,
    reachable_audio_shapes,
)
from vllm_torchtpu.models.muse_spark.layers import MuseRMSNorm
from vllm_torchtpu.models.muse_spark.multimodal import (
    MuseSparkForConditionalGeneration,
)
from vllm_torchtpu.utils import synchronize_tensors

PATCH_SIZES = (2, 3)
PATCH_SIZE = 6
LATENT_CHANNELS = 8


def _build_encoder(dtype=torch.float32, device="cpu"):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.utils.torch_utils import set_default_torch_dtype

    config = VllmConfig(device_config=DeviceConfig("cpu")) if device == "cpu" else None
    with (
        set_current_vllm_config(config or VllmConfig()),
        set_default_torch_dtype(dtype),
    ):
        return AutoEncoder(
            latent_channels=LATENT_CHANNELS,
            patch_size=PATCH_SIZE,
            kernel_size=3,
            patchify_sizes=PATCH_SIZES,
            d_models=(4, 8),
            n_layers=(2, 2),
            prefix="model.audio_tower",
        ).eval()


@pytest.fixture
def encoder(monkeypatch):
    """The CPU reference: FP32, with torch's RMSNorm in place of vLLM's."""
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(upstream_audio, "RMSNorm", nn.RMSNorm)
        model = _build_encoder()
    torch.manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.3)
    # This fixture bypasses the loader that installs CPU GEMM dispatch.
    for module in model.modules():
        if isinstance(
            module,
            upstream_audio.ColumnParallelLinear | upstream_audio.RowParallelLinear,
        ):
            module.cpu_linear = F.linear
    return model


def upstream_encode(encoder: AutoEncoder, wav: torch.Tensor) -> torch.Tensor:
    return upstream_audio.AutoEncoder.forward(encoder, [wav])[0]


def waveforms(*lengths: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    return [torch.randn(n, generator=generator) for n in lengths]


def waveforms_of_tokens(counts: list[int], seed: int) -> list[torch.Tensor]:
    """Waveforms of these token counts, each of a random raw length."""
    rng = random.Random(seed)
    return waveforms(
        *(rng.randint((n - 1) * PATCH_SIZE + 1, n * PATCH_SIZE) for n in counts)
    )


def omni_with_audio(
    encoder: AutoEncoder, *, max_model_len=64, max_audio_items=4, max_batch_tokens=None
) -> MuseSparkForConditionalGeneration:
    model = MuseSparkForConditionalGeneration.__new__(MuseSparkForConditionalGeneration)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    model.model.language_model.tok_embeddings_norm = MuseRMSNorm(
        LATENT_CHANNELS, 1e-6, has_weight=False
    )
    model.model.audio_tower = encoder
    model._max_model_len = max_model_len
    model._audio_sample_rate = 24000
    model._max_audio_items = max_audio_items
    model._audio_batch_tokens = max_batch_tokens
    return model


def _forward_shapes(
    token_counts: list[int], max_batch_tokens: int
) -> set[tuple[int, int]]:
    """The (bucket, padded batch) shapes forward runs for these waveforms."""
    sizes: dict[int, int] = {}
    for count in token_counts:
        bucket = audio_bucket_tokens(count, max_batch_tokens)
        sizes[bucket] = sizes.get(bucket, 0) + 1
    shapes = set()
    for bucket, n in sizes.items():
        rows = max_batch_rows(bucket, max_batch_tokens)
        shapes |= {(bucket, rows)} if n >= rows else set()
        if n % rows:
            shapes.add((bucket, next_power_of_2(n % rows)))
    return shapes


def _requests(
    max_tokens: int, max_items: int, max_step_tokens: int, seed: int, count: int = 300
):
    """Random waveform token counts within the three limits."""
    rng = random.Random(seed)
    for _ in range(count):
        counts: list[int] = []
        for _ in range(rng.randint(1, max_items)):
            room = min(max_tokens, max_step_tokens - sum(counts))
            if room < 1:
                break
            counts.append(rng.randint(1, room))
        yield counts


@pytest.mark.parametrize(
    ("num_tokens", "max_bucket", "bucket"),
    [
        (1, None, 16),
        (16, None, 16),
        (17, None, 32),
        (33, None, 64),
        (513, None, 1024),
        (17, 40, 32),
        (35, 40, 40),
        (50, 40, 50),
    ],
)
def test_audio_bucket_tokens_rounds_up_to_a_power_of_two_within_the_cap(
    num_tokens, max_bucket, bucket
):
    assert audio_bucket_tokens(num_tokens, max_bucket) == bucket


def test_reachable_audio_shapes_stay_within_the_budget():
    shapes = reachable_audio_shapes(max_tokens=100, max_items=8, max_step_tokens=200)
    # Eight waveforms fit the 16-token bucket; 200 padded tokens per forward
    # hold 4 rows of 32, 2 of 64 and 1 of 128.
    assert shapes == [
        *((16, b) for b in (1, 2, 4, 8)),
        *((32, b) for b in (1, 2, 4)),
        *((64, b) for b in (1, 2)),
        (128, 1),
    ]


def test_reachable_audio_shapes_batch_at_most_4096_padded_tokens_with_video_on():
    """Without --limit-mm-per-prompt video is on and the encoder budget is
    76,800 tokens. A batched forward still holds at most 4,096 padded tokens;
    only a single waveform above that runs larger."""
    shapes = reachable_audio_shapes(32768, 8 * 999, 76800)
    assert max(bucket * batch for bucket, batch in shapes if batch > 1) == 4096
    assert (16, 256) in shapes and (16, 512) not in shapes
    assert [bucket for bucket, batch in shapes if bucket > 4096] == [8192, 16384, 32768]


def test_reachable_audio_shapes_cap_the_last_bucket_at_the_budget():
    # A 4,097-token waveform pads to the 4,097-token budget, not to 8,192.
    shapes = reachable_audio_shapes(4097, 8 * 999, 4097)
    assert shapes[-1] == (4097, 1)
    assert max(bucket * batch for bucket, batch in shapes) == 4097


@pytest.mark.parametrize(
    ("max_tokens", "budget"),
    [(100, 200), (200, 200), (600, 76800)],
    ids=["short", "up_to_budget", "video_budget"],
)
@pytest.mark.parametrize("max_items", [8, 8 * 999], ids=["limit_1", "default_limit"])
def test_reachable_audio_shapes_cover_every_request_within_the_limits(
    max_tokens, budget, max_items
):
    """vLLM's default per-prompt limit is 999, so without --limit-mm-per-prompt
    the item count does not bound a batch; the token budget and the 4,096-token
    forward cap do, also for a waveform that fills a budget that is not a power
    of two."""
    shapes = set(reachable_audio_shapes(max_tokens, max_items, budget))
    assert max(bucket * batch for bucket, batch in shapes) <= min(budget, 4096)
    for counts in _requests(max_tokens, max_items, budget, seed=0, count=100):
        assert _forward_shapes(counts, budget) <= shapes, counts


@torch.inference_mode()
def test_bucketed_forward_matches_upstream_per_waveform(encoder):
    wavs = waveforms(1, 6, 7, 95, 96, 97, 200)
    expected = [upstream_encode(encoder, wav) for wav in wavs]
    shapes = []
    encode = encoder._encode_prefill

    def record(x):
        shapes.append(tuple(x.shape))
        return encode(x)

    encoder._encode_prefill = record

    actual = encoder(wavs)

    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    # Five waveforms share the 16-token bucket and pad to a batch of eight.
    assert shapes == [
        (8, 16 * PATCH_SIZE, 1),
        (1, 32 * PATCH_SIZE, 1),
        (1, 64 * PATCH_SIZE, 1),
    ]


@torch.inference_mode()
def test_bucketed_forward_splits_a_bucket_at_the_token_budget(encoder):
    wavs = waveforms(*range(5, 96, 10))
    expected = [upstream_encode(encoder, wav) for wav in wavs]
    shapes = []
    encode = encoder._encode_prefill

    def record(x):
        shapes.append(tuple(x.shape))
        return encode(x)

    encoder._encode_prefill = record

    actual = encoder(wavs, max_batch_tokens=64)

    # Ten 16-token-bucket waveforms in forwards of at most 64 padded tokens.
    assert shapes == [(4, 16 * PATCH_SIZE, 1)] * 2 + [(2, 16 * PATCH_SIZE, 1)]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_bucketed_forward_pads_to_a_budget_below_the_next_power_of_two(encoder):
    (wav,) = waveforms(35 * PATCH_SIZE)
    shapes = []
    encode = encoder._encode_prefill

    def record(x):
        shapes.append(tuple(x.shape))
        return encode(x)

    encoder._encode_prefill = record

    (actual,) = encoder([wav], max_batch_tokens=40)

    assert shapes == [(1, 40 * PATCH_SIZE, 1)]
    torch.testing.assert_close(
        actual, upstream_encode(encoder, wav), rtol=1e-5, atol=1e-5
    )


@torch.inference_mode()
@pytest.mark.parametrize("layout", ["list", "stacked", "flat"])
def test_encode_audio_normalizes_each_waveform_in_input_order(encoder, layout):
    model = omni_with_audio(encoder)
    wavs = waveforms(40, 40, 40) if layout == "stacked" else waveforms(130, 5, 40)
    norm = model.model.language_model.tok_embeddings_norm
    expected = [norm(upstream_encode(encoder, wav)) for wav in wavs]

    if layout == "list":
        actual = model._encode_audio(wavs)
    elif layout == "stacked":
        actual = model._encode_audio(torch.stack(wavs))
    else:
        counts = torch.tensor([wav.numel() for wav in wavs])
        actual = model._encode_audio(torch.cat(wavs), counts)

    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_processor_keeps_raw_waveforms_on_the_host():
    """Batching for the device leaves raw waveforms on the CPU, where the audio
    tower pads them, and still moves images."""
    from transformers import BatchFeature
    from vllm.multimodal.inputs import MultiModalKwargsItems
    from vllm.multimodal.utils import group_and_batch_mm_kwargs

    from vllm_torchtpu.models.muse_spark.multimodal import (
        MuseSparkHostAudioProcessor,
    )

    factory = MuseSparkForConditionalGeneration._processor_factory
    assert factory.processor is MuseSparkHostAudioProcessor
    hf_inputs = BatchFeature(
        {
            "input_features": [torch.randn(30), torch.randn(50)],
            "audio_token_counts": torch.tensor([5, 9]),
            "images": [torch.randn(3, 8, 8)],
            "image_patch_counts": torch.tensor([4]),
        }
    )
    processor = MuseSparkHostAudioProcessor.__new__(MuseSparkHostAudioProcessor)
    items = MultiModalKwargsItems.from_hf_inputs(
        hf_inputs, processor._get_mm_fields_config(hf_inputs, {})
    )

    batches = {
        modality: kwargs
        for modality, _, kwargs in group_and_batch_mm_kwargs(
            [(m, item) for m, its in items.items() for item in its], device="meta"
        )
    }

    assert [w.device.type for w in batches["audio"]["input_features"]] == ["cpu"] * 2
    assert [x.device.type for x in batches["image"]["images"]] == ["meta"]


def test_encode_audio_rejects_flat_samples_that_disagree_with_counts(encoder):
    model = omni_with_audio(encoder)
    with pytest.raises(ValueError, match="do not match audio_sample_counts"):
        model._encode_audio(torch.zeros(10), torch.tensor([4, 5]))


def test_model_has_the_runner_audio_warmup_capability():
    from vllm_torchtpu.runner.mm_encoder_manager import SupportsAudioEncoderWarmup

    assert issubclass(MuseSparkForConditionalGeneration, SupportsAudioEncoderWarmup)


@torch.inference_mode()
@pytest.mark.parametrize("max_items", [4, 4 * 999], ids=["limit_1", "default_limit"])
def test_audio_warmup_compiles_every_serving_shape(encoder, max_items):
    """After the warmup, requests of any raw length and count within the limits
    reuse its graphs: the compile records one graph per shape, then none."""
    graphs = []

    def counting_backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    encoder._encode_prefill = torch.compile(
        encoder._encode_prefill, backend=counting_backend, fullgraph=True, dynamic=False
    )
    model = omni_with_audio(encoder, max_model_len=64, max_audio_items=max_items)
    requests = list(_requests(64, max_items, 128, seed=1, count=100))

    # Above the shape count; serving widens Dynamo's limit the same way.
    with torch._dynamo.config.patch(recompile_limit=64):
        model.precompile_audio_encoder(max_step_tokens=128)
        warmed = len(graphs)
        for seed, counts in enumerate(requests):
            model._encode_audio(waveforms_of_tokens(counts, seed))

    assert warmed == len(reachable_audio_shapes(64, max_items, 128))
    assert len(graphs) == warmed


def test_audio_warmup_stops_at_the_audio_decode_limit(encoder, monkeypatch):
    """The warmup stops at the tokens VLLM_MAX_AUDIO_DECODE_DURATION_S holds."""
    monkeypatch.setenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", "1")
    model = omni_with_audio(encoder, max_model_len=4096, max_audio_items=1)
    model._audio_sample_rate = 20 * PATCH_SIZE
    buckets = []
    model._encode_audio = lambda wavs: buckets.append(wavs[0].numel() // PATCH_SIZE)
    model.precompile_audio_encoder(max_step_tokens=4096)
    assert max(buckets) == 32


def test_audio_warmup_synchronizes_tpu_outputs(encoder, monkeypatch):
    """Warmup waits for each TPU bucket output so wait=False compiles finish."""
    from vllm_torchtpu.models.muse_spark import multimodal

    model = omni_with_audio(encoder, max_model_len=32, max_audio_items=1)
    synced = []
    monkeypatch.setattr(
        multimodal,
        "synchronize_tensors",
        lambda tensors, wait=True: synced.append((tensors, wait)),
    )
    model.precompile_audio_encoder(max_step_tokens=32)
    assert synced == []

    returned = []

    def fake_encode(wavs):
        out = [SimpleNamespace(device=SimpleNamespace(type="tpu"))] * len(wavs)
        returned.append(out)
        return out

    monkeypatch.setattr(model, "_encode_audio", fake_encode)
    model.precompile_audio_encoder(max_step_tokens=32)
    assert len(returned) == len(reachable_audio_shapes(32, 1, 32))
    assert synced == [(out, True) for out in returned]


def _tpu_encoder(reference: AutoEncoder) -> AutoEncoder:
    """The reference's weights in a BF16 TPU encoder built from the production
    modules (vLLM's RMSNorm), processed as the loader processes them."""
    model = _build_encoder(torch.bfloat16, device="tpu")
    model.load_state_dict(reference.state_dict())
    model.to("tpu")
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(module)
    return model


def _round_to_bfloat16(model: nn.Module) -> None:
    """Hold the reference to the BF16 weights the TPU encoder runs."""
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(parameter.bfloat16().float())


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@torch.inference_mode()
def test_tpu_bf16_encoder_matches_cpu_reference(encoder, compiled):
    _round_to_bfloat16(encoder)
    # Five waveforms share the 16-token bucket and pad to a batch of eight.
    wavs = waveforms(1, 6, 7, 95, 96, 97, 200)
    norm = omni_with_audio(encoder).model.language_model.tok_embeddings_norm
    expected = [norm(upstream_encode(encoder, wav)) for wav in wavs]
    model = omni_with_audio(_tpu_encoder(encoder)).to("tpu")
    if compiled:
        # As MuseSparkForConditionalGeneration compiles it with compile_mm_encoder.
        tower = model.model.audio_tower
        tower._encode_prefill = torch.compile(
            tower._encode_prefill, backend="tpu", fullgraph=True, dynamic=False
        )

    actual = [x.cpu().float() for x in model._encode_audio([w.to("tpu") for w in wavs])]

    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)
        assert (got - want).abs().mean() < 1e-2


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@torch.inference_mode()
def test_tpu_audio_warmup_covers_the_bucket_encoder(encoder, compiled):
    """Requests of new raw lengths and counts after the warmup add no TPU
    programs to what `_encode_audio` runs: the host padding, the bucket encoder
    and the norm. Consuming the per-waveform slices it returns (the runner's
    merge into the text embeddings) runs programs shaped by each request's token
    count, which this does not cover."""
    model = omni_with_audio(_tpu_encoder(encoder), max_model_len=64).to("tpu")
    if compiled:
        tower = model.model.audio_tower
        tower._encode_prefill = torch.compile(
            tower._encode_prefill, backend="tpu", fullgraph=True, dynamic=False
        )
    with torch._dynamo.config.patch(recompile_limit=64):
        model.precompile_audio_encoder(max_step_tokens=128)
        entries = len(torch.tpu._get_cache_stats().per_entry_stats)
        for seed, counts in enumerate(_requests(64, 4, 128, seed=2, count=20)):
            wavs = [w.to("tpu") for w in waveforms_of_tokens(counts, seed)]
            # Drain wait=False compilations on the base bucket buffers without
            # materializing the per-waveform views.
            synchronize_tensors(model._encode_audio(wavs))

    assert len(torch.tpu._get_cache_stats().per_entry_stats) == entries
