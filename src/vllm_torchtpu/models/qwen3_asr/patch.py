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
"""Qwen3-ASR patches.

vLLM 0.34.0 runs Qwen3-ASR's audio tower (`Qwen3OmniMoeAudioEncoder.forward`) at
shapes that follow the clip lengths, so on TPU a new length compiles again. The
patch runs the tower at a few static shapes instead, and compiles them in warmup.

The tower cuts a clip into chunks of 100 mel frames (13 tokens after the CNN),
and attends within windows of 8 chunks. Both are independent of the clip's
length, so chunks of several clips can share a padded batch:

- clips are packed on the host into a bucket of 8 to 128 chunks;
- `cu_seqlens` keeps clips, attention windows and padding apart;
- each clip's tokens are sliced out of the bucket's output.

Outputs match vLLM's, with one exception: vLLM pads chunks to the longest one in
the batch, so a clip under 100 frames gets a slightly different last token alone
than beside a longer clip. Buckets always give it the second result.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# The last two subclass the first in vLLM and share its audio path.
_ARCHITECTURES = frozenset(
    {
        "Qwen3ASRForConditionalGeneration",
        "Qwen3ASRRealtimeGeneration",
        "Qwen3ASRForcedAlignerForTokenClassification",
    }
)

# Chunks per bucket. A chunk is about one second of audio, so 32 holds the 30 s
# clips `/v1/audio/transcriptions` cuts, and longer clips take several buckets.
_CHUNK_BUCKETS = (8, 16, 32, 64, 128)


class _Piece(NamedTuple):
    """Consecutive chunks of one clip that run in one bucket."""

    clip: int
    frame_start: int
    num_frames: int
    num_chunks: int


def _bucket_for(num_chunks: int) -> int:
    return next(bucket for bucket in _CHUNK_BUCKETS if num_chunks <= bucket)


def _split_clips(
    feature_lens: Sequence[int], chunk_frames: int, chunks_per_window: int
) -> list[_Piece]:
    """Cut clips longer than the largest bucket, between attention windows only,
    so that no attention window is cut."""
    max_chunks = _CHUNK_BUCKETS[-1] // chunks_per_window * chunks_per_window
    if max_chunks == 0:
        raise ValueError(
            f"An attention window of {chunks_per_window} chunks exceeds the largest "
            f"audio bucket ({_CHUNK_BUCKETS[-1]} chunks)."
        )
    max_frames = max_chunks * chunk_frames
    pieces = []
    clip_start = 0
    for clip, clip_frames in enumerate(feature_lens):
        if clip_frames <= 0:
            raise ValueError(f"Audio clip {clip} has {clip_frames} mel frames.")
        for offset in range(0, clip_frames, max_frames):
            num_frames = min(max_frames, clip_frames - offset)
            pieces.append(
                _Piece(
                    clip,
                    clip_start + offset,
                    num_frames,
                    -(-num_frames // chunk_frames),
                )
            )
        clip_start += clip_frames
    return pieces


def _pack_pieces(pieces: Sequence[_Piece]) -> list[list[_Piece]]:
    """Group pieces, in order, into batches that fit the largest bucket."""
    groups: list[list[_Piece]] = []
    room = 0
    for piece in pieces:
        if piece.num_chunks > room:
            groups.append([])
            room = _CHUNK_BUCKETS[-1]
        groups[-1].append(piece)
        room -= piece.num_chunks
    return groups


def _build_bucket(
    tower: Any, features: torch.Tensor, group: Sequence[_Piece]
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """A group's host inputs at its bucket's shapes, and each piece's token span.

    Returns mel chunks `[bucket, 1, mel, chunk_frames]` and `cu_seqlens`
    `[2 * bucket + 1]`. A piece of `n` chunks adds at most `n` window ends and
    one end of its last chunk's padding tokens, so `cu_seqlens` always fits.
    """
    chunk_frames = tower.n_window * 2
    chunk_tokens = tower._get_cnn_output_lengths(chunk_frames)
    window_tokens = tower.n_window_infer // chunk_frames * chunk_tokens
    bucket = _bucket_for(sum(piece.num_chunks for piece in group))

    mel = features.new_zeros(features.shape[0], bucket * chunk_frames)
    ends = [0]
    spans = []
    chunk = 0
    for piece in group:
        frame = chunk * chunk_frames
        mel[:, frame : frame + piece.num_frames] = features[
            :, piece.frame_start : piece.frame_start + piece.num_frames
        ]
        full_chunks, tail_frames = divmod(piece.num_frames, chunk_frames)
        num_tokens = full_chunks * chunk_tokens
        if tail_frames:
            num_tokens += tower._get_cnn_output_lengths(tail_frames)
        start = chunk * chunk_tokens
        end = start + num_tokens
        spans.append((start, end))
        ends.extend(range(start + window_tokens, end, window_tokens))
        ends.append(end)
        chunk += piece.num_chunks
        if end < chunk * chunk_tokens:
            ends.append(chunk * chunk_tokens)
    ends += [bucket * chunk_tokens] * (2 * bucket + 1 - len(ends))

    chunks = mel.reshape(-1, bucket, chunk_frames).transpose(0, 1).unsqueeze(1)
    return chunks.contiguous(), torch.tensor(ends, dtype=torch.int32), spans


def _encode_audio_bucket(
    self, chunks: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """The audio tower at one bucket's static shapes.

    Adapted from vLLM 0.34.0 `Qwen3OmniMoeAudioEncoder.forward`:
    - takes padded chunks and `cu_seqlens`, which upstream derives on the device;
    - keeps each chunk's padding tokens instead of dropping them by a mask, whose
      output shape follows the data. `cu_seqlens` keeps them out of attention.
    """
    tower = self.audio_tower
    hidden = F.gelu(tower.conv2d1(chunks))
    hidden = F.gelu(tower.conv2d2(hidden))
    hidden = F.gelu(tower.conv2d3(hidden))
    hidden = tower.conv_out(hidden.permute(0, 3, 1, 2).flatten(2))
    positions = tower.positional_embedding.positional_embedding[: hidden.shape[1]]
    hidden = (hidden + positions.to(hidden.dtype)).flatten(0, 1)
    # TPU attention reads `cu_seqlens` alone; `max_seqlen` is for flash-attn.
    for layer in tower.layers:
        hidden = layer(hidden, cu_seqlens, None)
    return tower.proj2(tower.act(tower.proj1(tower.ln_post(hidden))))


def _run_audio_bucket(
    self, chunks: torch.Tensor, cu_seqlens: torch.Tensor, wait: bool = False
) -> torch.Tensor:
    """Upload a bucket's host inputs and run it, compiled unless the engine is
    eager."""
    device = self.audio_tower.device
    encode = self.__dict__.get("_compiled_audio_bucket")
    if encode is None:
        encode = self.encode_audio_bucket
        if device.type == "tpu" and not self.vllm_config.model_config.enforce_eager:
            encode = torch.compile(
                self.encode_audio_bucket, backend="tpu", fullgraph=True, dynamic=False
            )
        self.__dict__["_compiled_audio_bucket"] = encode
    output = encode(chunks.to(device), cu_seqlens.to(device))
    if device.type == "tpu":
        # Ends the deferred program at the bucket's shape; the callers' slices
        # would otherwise fuse the clip lengths into it.
        synchronize_tensors(output, wait=wait)
    return output


def _process_audio_input(self, audio_input: Any) -> tuple[torch.Tensor, ...]:
    """Encode a batch of clips through static buckets.

    Replaces vLLM 0.34.0 `Qwen3ASRForConditionalGeneration._process_audio_input`,
    with the same per-clip outputs.
    """
    tower = self.audio_tower
    # TODO: vLLM uploads the mel features before this call. Keeping the field on
    # the CPU (`keep_on_cpu`) would save the copy back.
    features = audio_input["input_features"].to("cpu", tower.dtype)
    feature_lens = audio_input["audio_feature_lengths"].flatten().tolist()
    chunk_frames = tower.n_window * 2
    pieces = _split_clips(
        feature_lens, chunk_frames, tower.n_window_infer // chunk_frames
    )
    outputs: list[list[torch.Tensor]] = [[] for _ in feature_lens]
    for group in _pack_pieces(pieces):
        chunks, cu_seqlens, spans = _build_bucket(tower, features, group)
        hidden = _run_audio_bucket(self, chunks, cu_seqlens)
        for piece, (start, end) in zip(group, spans):
            outputs[piece.clip].append(hidden[start:end])
    return tuple(parts[0] if len(parts) == 1 else torch.cat(parts) for parts in outputs)


def _precompile_audio_encoder(self, max_step_tokens: int) -> None:
    """`SupportsAudioEncoderWarmup.precompile_audio_encoder` for Qwen3-ASR.

    A chunk gives at least one token, so a step within `max_step_tokens` holds
    at most that many chunks.
    """
    tower = self.audio_tower
    for bucket in _CHUNK_BUCKETS:
        num_frames = bucket * tower.n_window * 2
        features = torch.zeros(tower.num_mel_bins, num_frames, dtype=tower.dtype)
        chunks, cu_seqlens, _ = _build_bucket(
            tower, features, [_Piece(0, 0, num_frames, bucket)]
        )
        _run_audio_bucket(self, chunks, cu_seqlens, wait=True)
        if bucket >= max_step_tokens:
            break


# TODO: delete this patch once vLLM's Qwen3-ASR implements
# `SupportsEncoderCudaGraph` in the pinned release and `MMEncoderManager` runs its
# audio budgets on TPU.
def maybe_patch_qwen3_asr_audio_buckets(
    model_config: ModelConfig | None = None,
) -> bool | None:
    """Run Qwen3-ASR's audio tower at static shapes, compiled in warmup."""
    if model_config is None or _ARCHITECTURES.isdisjoint(
        model_config.architectures or ()
    ):
        return False
    from vllm.model_executor.models import qwen3_asr

    model_cls = qwen3_asr.Qwen3ASRForConditionalGeneration
    model_cls.encode_audio_bucket = _encode_audio_bucket
    model_cls._process_audio_input = _process_audio_input
    model_cls.precompile_audio_encoder = _precompile_audio_encoder
    logger.info("Applied TPU patch: Qwen3-ASR encodes audio at static bucket shapes.")
    return None
