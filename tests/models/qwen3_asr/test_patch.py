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
"""Qwen3-ASR's audio buckets against vLLM's own encoder forward, on the CPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.models import qwen3_asr
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
    SinusoidsPositionEmbedding,
)

from vllm_torchtpu.models.qwen3_asr import patch

_MEL, _DIM, _HEADS = 16, 32, 4


class _Layer(nn.Module):
    """An encoder layer whose attention reads `cu_seqlens` as the TPU's does:
    a token attends to the tokens between the same two boundaries."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(_DIM)
        self.qkv = nn.Linear(_DIM, 3 * _DIM)
        self.out = nn.Linear(_DIM, _DIM)

    def forward(self, hidden, cu_seqlens, max_seqlen):
        seq = hidden.shape[0]
        segment = (cu_seqlens[:, None] <= torch.arange(seq)).sum(0)
        q, k, v = (
            x.view(seq, _HEADS, -1).transpose(0, 1)
            for x in self.qkv(self.norm(hidden)).chunk(3, -1)
        )
        mask = segment[:, None] == segment[None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return hidden + self.out(out.transpose(0, 1).reshape(seq, _DIM))


class _Tower(nn.Module):
    """vLLM's audio encoder with small plain-torch layers, so it needs no
    parallel state. `forward` is vLLM's."""

    forward = Qwen3OmniMoeAudioEncoder.forward
    _get_cnn_output_lengths = Qwen3OmniMoeAudioEncoder._get_cnn_output_lengths
    dtype = Qwen3OmniMoeAudioEncoder.dtype
    device = Qwen3OmniMoeAudioEncoder.device

    def __init__(self):
        super().__init__()
        self.n_window, self.n_window_infer, self.conv_chunksize = 50, 800, 500
        self.num_mel_bins = _MEL
        self.positional_embedding = SinusoidsPositionEmbedding(1500, _DIM)
        self.conv2d1 = nn.Conv2d(1, 8, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(8, 8, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(8, 8, 3, 2, padding=1)
        self.conv_out = nn.Linear(8 * _MEL // 8, _DIM, bias=False)
        self.layers = nn.ModuleList(_Layer() for _ in range(2))
        self.ln_post = nn.LayerNorm(_DIM)
        self.proj1, self.act = nn.Linear(_DIM, _DIM), nn.GELU()
        self.proj2 = nn.Linear(_DIM, 24)

    def compute_attn_mask_seqlen(self, cu_seqlens):
        return None


@pytest.fixture
def model(monkeypatch):
    """A patched Qwen3-ASR model that holds only the audio tower."""
    model_cls = qwen3_asr.Qwen3ASRForConditionalGeneration
    for name in (
        "encode_audio_bucket",
        "_process_audio_input",
        "precompile_audio_encoder",
    ):
        monkeypatch.setattr(model_cls, name, None, raising=False)
    config = SimpleNamespace(architectures=["Qwen3ASRForConditionalGeneration"])
    assert patch.maybe_patch_qwen3_asr_audio_buckets(config) is None
    torch.manual_seed(0)
    model = object.__new__(model_cls)
    nn.Module.__init__(model)
    model.audio_tower = _Tower()
    return model


def _audio(lens):
    generator = torch.Generator().manual_seed(1)
    return {
        "input_features": torch.randn(_MEL, sum(lens), generator=generator),
        "audio_feature_lengths": torch.tensor(lens),
    }


def _record_shapes(model):
    shapes = []

    def encode(chunks, cu_seqlens):
        shapes.append((tuple(chunks.shape), tuple(cu_seqlens.shape)))
        return type(model).encode_audio_bucket(model, chunks, cu_seqlens)

    model.__dict__["_compiled_audio_bucket"] = encode
    return shapes


@pytest.mark.parametrize(
    "lens",
    [
        [100],
        [101],
        [799],
        [800],
        [801],
        [3000],
        [12800],  # fills the largest bucket
        [12801],  # one frame over it
        [30050],  # three buckets
        [250, 100, 7, 1633, 1],  # full and partial chunks in one bucket
        [9000, 9000, 120],  # clips that do not share a bucket
        [1] * 128 + [100],  # the most `cu_seqlens` boundaries, then one more clip
    ],
)
@torch.no_grad()
def test_buckets_match_upstream(model, lens):
    """Every clip's embeddings are upstream's, however clips are packed."""
    audio = _audio(lens)
    tokens = qwen3_asr._get_feat_extract_output_lengths(torch.tensor(lens))
    expected = model.audio_tower(
        audio["input_features"], audio["audio_feature_lengths"], tokens
    ).split(tokens.tolist())
    actual = model._process_audio_input(audio)
    assert [len(clip) for clip in actual] == tokens.tolist()
    for ours, theirs in zip(actual, expected):
        torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_serving_runs_only_warmed_shapes(model):
    """No clip length or batch gives the encoder a shape warmup did not run."""
    shapes = _record_shapes(model)
    model.precompile_audio_encoder(max_step_tokens=4096)
    warmed = set(shapes)
    assert len(warmed) == len(shapes) == len(patch._CHUNK_BUCKETS)
    shapes.clear()
    generator = torch.Generator().manual_seed(2)
    for _ in range(40):
        count = int(torch.randint(1, 6, (), generator=generator))
        lens = torch.randint(1, 6000, (count,), generator=generator).tolist()
        model._process_audio_input(_audio(lens))
    assert shapes and set(shapes) <= warmed


@torch.no_grad()
def test_warmup_stops_at_the_step_budget(model):
    """A step of 13 tokens holds at most 13 chunks, which take 16."""
    shapes = _record_shapes(model)
    model.precompile_audio_encoder(max_step_tokens=13)
    assert [chunks[0] for chunks, _ in shapes] == [8, 16]


def test_empty_clip_is_rejected(model):
    with pytest.raises(ValueError, match="clip 1 has 0 mel frames"):
        model._process_audio_input(_audio([100, 0]))


@pytest.mark.parametrize(
    "model_config",
    [None, SimpleNamespace(architectures=["Qwen3ForCausalLM"])],
)
def test_other_models_are_not_patched(model_config):
    assert patch.maybe_patch_qwen3_asr_audio_buckets(model_config) is False
