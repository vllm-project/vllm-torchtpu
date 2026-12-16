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
"""Decode and resample a WAV file with the `multimodal` extra's packages."""

import io
import wave

import numpy as np
import pytest
from vllm.multimodal.audio import AudioResampler
from vllm.multimodal.media.audio import load_audio


def test_load_audio_and_resample_wav():
    source_rate, target_rate, tone_hz = 44100, 16000, 440.0
    t = np.arange(source_rate) / source_rate
    pcm = np.round(0.5 * 32767 * np.sin(2 * np.pi * tone_hz * t)).astype(np.int16)
    wav = io.BytesIO()
    with wave.open(wav, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(source_rate)
        f.writeframes(pcm.tobytes())
    wav.seek(0)

    audio, rate = load_audio(wav, sr=None)
    assert rate == source_rate
    resampled = AudioResampler(target_sr=target_rate).resample(audio, orig_sr=rate)

    assert abs(resampled.shape[0] - target_rate) <= 32
    spectrum = np.abs(np.fft.rfft(resampled))
    peak_hz = np.fft.rfftfreq(resampled.shape[0], 1 / target_rate)[spectrum.argmax()]
    assert peak_hz == pytest.approx(tone_hz, abs=1.0)
