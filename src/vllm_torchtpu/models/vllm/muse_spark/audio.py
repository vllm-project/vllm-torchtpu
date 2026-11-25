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

from vllm_torchtpu.utils import synchronize_tensors

_MIN_BUCKET_TOKENS = 16


def _next_power_of_two(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def audio_bucket_tokens(num_tokens: int) -> int:
    """Token length that a waveform of ``num_tokens`` tokens is padded to."""
    return max(_MIN_BUCKET_TOKENS, _next_power_of_two(num_tokens))


def reachable_audio_shapes(
    max_tokens: int, max_items: int, max_step_tokens: int
) -> list[tuple[int, int]]:
    """The (bucket tokens, padded batch size) pairs ``forward`` can run.

    ``max_tokens`` bounds one waveform, ``max_items`` the waveforms in one
    call, and ``max_step_tokens`` their total. Every waveform in a bucket above
    the smallest has more than half of its tokens, which bounds how many fit.
    """
    shapes = []
    bucket = _MIN_BUCKET_TOKENS
    while bucket <= audio_bucket_tokens(max_tokens):
        min_tokens = 1 if bucket == _MIN_BUCKET_TOKENS else bucket // 2 + 1
        items = max(1, min(max_items, max_step_tokens // min_tokens))
        batch = 1
        while batch <= _next_power_of_two(items):
            shapes.append((bucket, batch))
            batch *= 2
        bucket *= 2
    return shapes


class AutoEncoder(UpstreamAutoEncoder):
    """Upstream AutoEncoder with bucketed, batched waveform encoding."""

    def forward(
        self,
        wavs: list[torch.Tensor],
        post: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """Encode raw waveforms into [num_tokens, latent_channels] embeddings.

        ``post`` runs on each padded bucket output, before it is split.
        """
        param = next(self.parameters())
        samples = [
            wav.detach().to("cpu").reshape(-1, self.data_channels) for wav in wavs
        ]
        num_tokens = [-(-x.shape[0] // self.patch_size) for x in samples]
        buckets: dict[int, list[int]] = {}
        for index, count in enumerate(num_tokens):
            buckets.setdefault(audio_bucket_tokens(count), []).append(index)

        embeds: dict[int, torch.Tensor] = {}
        for bucket, indices in buckets.items():
            length = bucket * self.patch_size
            rows = [
                F.pad(samples[i], (0, 0, 0, length - samples[i].shape[0]))
                for i in indices
            ]
            rows += [torch.zeros_like(rows[0])] * (
                _next_power_of_two(len(rows)) - len(rows)
            )
            batch = torch.stack(rows).to(device=param.device, dtype=param.dtype)
            out = self._encode_prefill(batch)
            if post is not None:
                out = post(out)
            if out.device.type == "tpu":
                # Ends the deferred program at the bucket shape; the slices
                # below would otherwise fuse raw lengths into it.
                synchronize_tensors(out)
            for row, index in enumerate(indices):
                embeds[index] = out[row, : num_tokens[index]]
        return [embeds[index] for index in range(len(wavs))]
