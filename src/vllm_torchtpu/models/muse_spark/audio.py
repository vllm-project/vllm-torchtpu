# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Muse Spark waveform AutoEncoder for TPU.

Upstream source: ``AutoEncoder`` in ``vllm/models/muse_spark/common/audio.py``.
``forward`` right-pads waveforms on the host to power-of-two token buckets and
batch sizes, so ``_encode_prefill`` runs a few static shapes. Every layer is
causal or per token, so right padding leaves the kept tokens unchanged.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from vllm.models.muse_spark.common.audio import AutoEncoder as UpstreamAutoEncoder

from vllm_torchtpu.math_utils import next_power_of_2
from vllm_torchtpu.utils import synchronize_tensors

_MIN_BUCKET_TOKENS = 16
_MAX_FORWARD_TOKENS = 4096


def audio_bucket_tokens(num_tokens: int, max_bucket: int | None = None) -> int:
    """Token length that a waveform of ``num_tokens`` tokens is padded to: a
    power of two of at least 16, capped at ``max_bucket`` but never below the
    waveform."""
    bucket = max(_MIN_BUCKET_TOKENS, next_power_of_2(max(num_tokens, 1)))
    if max_bucket is not None:
        bucket = min(bucket, max(max_bucket, num_tokens))
    return bucket


def max_batch_rows(bucket: int, max_batch_tokens: int) -> int:
    """Largest power-of-two batch of ``bucket``-token rows that keeps a forward
    within ``max_batch_tokens`` and ``_MAX_FORWARD_TOKENS`` padded tokens (at
    least one row)."""
    rows = max(1, min(max_batch_tokens, _MAX_FORWARD_TOKENS) // bucket)
    return 1 << (rows.bit_length() - 1)


def reachable_audio_shapes(
    max_tokens: int, max_items: int, max_step_tokens: int
) -> list[tuple[int, int]]:
    """The (bucket tokens, padded batch size) pairs ``forward`` can run with
    ``max_batch_tokens=max_step_tokens``.

    ``max_tokens`` (at most ``max_step_tokens``) bounds one waveform,
    ``max_items`` the waveforms in one call, and ``max_step_tokens`` their
    total. Every waveform in a bucket above the smallest has more tokens than
    the bucket below, which bounds how many fit.
    """
    last = audio_bucket_tokens(max_tokens, max_step_tokens)
    buckets = [_MIN_BUCKET_TOKENS]
    while buckets[-1] < last:
        buckets.append(min(buckets[-1] * 2, last))
    shapes = []
    for i, bucket in enumerate(buckets):
        min_tokens = buckets[i - 1] + 1 if i else 1
        items = max(1, min(max_items, max_step_tokens // min_tokens))
        batch = 1
        largest = min(next_power_of_2(items), max_batch_rows(bucket, max_step_tokens))
        while batch <= largest:
            shapes.append((bucket, batch))
            batch *= 2
    return shapes


class AutoEncoder(UpstreamAutoEncoder):
    """Upstream AutoEncoder with bucketed, batched waveform encoding."""

    def forward(
        self,
        wavs: list[torch.Tensor],
        post: Callable[[torch.Tensor], torch.Tensor] | None = None,
        max_batch_tokens: int | None = None,
    ) -> list[torch.Tensor]:
        """Encode raw waveforms into [num_tokens, latent_channels] embeddings.

        ``post`` runs on each padded bucket output, before it is split. Batches
        stay within ``max_batch_tokens`` and ``_MAX_FORWARD_TOKENS`` padded
        tokens; longer waveforms run alone.
        """
        param = next(self.parameters())
        samples = [
            wav.detach().to("cpu").reshape(-1, self.data_channels) for wav in wavs
        ]
        num_tokens = [-(-x.shape[0] // self.patch_size) for x in samples]
        buckets: dict[int, list[int]] = {}
        for index, count in enumerate(num_tokens):
            buckets.setdefault(audio_bucket_tokens(count, max_batch_tokens), []).append(
                index
            )

        batches = []
        for bucket, indices in buckets.items():
            rows = max_batch_rows(bucket, max_batch_tokens or _MAX_FORWARD_TOKENS)
            batches += [
                (bucket, indices[i : i + rows]) for i in range(0, len(indices), rows)
            ]

        embeds: dict[int, torch.Tensor] = {}
        for bucket, indices in batches:
            length = bucket * self.patch_size
            rows = [
                F.pad(samples[i], (0, 0, 0, length - samples[i].shape[0]))
                for i in indices
            ]
            rows += [torch.zeros_like(rows[0])] * (
                next_power_of_2(len(rows)) - len(rows)
            )
            batch = torch.stack(rows).to(device=param.device, dtype=param.dtype)
            out = self._encode_prefill(batch)
            if post is not None:
                out = post(out)
            if out.device.type == "tpu":
                # Ends the deferred program at the bucket shape; the slices
                # below would otherwise fuse raw lengths into it. The host does
                # not read it, so it only enqueues.
                synchronize_tensors(out, wait=False)
            for row, index in enumerate(indices):
                embeds[index] = out[row, : num_tokens[index]]
        return [embeds[index] for index in range(len(wavs))]
