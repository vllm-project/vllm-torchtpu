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
"""One-pass OpenCV decode for vLLM's frame-sampling video loaders.

vLLM's `decode_opencv` reads the source metadata with `get_video_metadata`,
which opens the stream a second time and seeks to its end and back to check
that the frames the header claims are presentable. That seek decodes: on a
61-frame 480x832 H.264 clip it costs 73 ms of a 126 ms load. `decode_opencv`
here trusts the header count and reads the sampled frames on one stream. When
the sampled indices end at the header's last frame and every frame up to it
decodes, the check can lower the count only if the frame its seek lands on
has a timestamp that, at the average frame rate, places it two or more frames
before its real position. That cannot happen when every frame's timestamp
sits on the grid of the average rate, so then the frames are upstream's. When
the read cannot show that (a variable frame rate, a frame that fails, a loader
that seeks past frames), the check runs after the read, which costs what
upstream's load does, and the frames are read again only if it lowers the
count. Otherwise (no header count or frame rate, other indices, frame
recovery) it takes upstream's path.

OpenCV caps FFmpeg's decoder at min(CPUs, 16) threads but gives its frame
converter (swscale) every CPU, unless OPENCV_FFMPEG_THREADS (or a capture's
CAP_PROP_N_THREADS) sets both. On a 224-CPU host that takes vLLM's decode of a
61-frame 480x832 H.264 clip from 37 to 54 ms; 12 to 20 threads decode it in
37-39 ms, with the same frames at every count. Installing the patch sets the
default to the decoder's cap within this process's CPU quota.

`decode_opencv` is a drop-in for its namesake in `vllm.multimodal.
video_decoders.opencv` of vLLM 0.34.0 (the tests pin the upstream sources by
hash), written to move there unchanged.
"""

from __future__ import annotations

import os
from typing import Any

import numpy.typing as npt
from vllm.multimodal.video_decoders import opencv
from vllm.multimodal.video_decoders.base import (
    VideoSourceMetadata,
    VideoTargetMetadata,
    check_frame_pixel_limit,
)
from vllm.utils import torch_utils

# TODO(https://github.com/vllm-project/vllm/issues/74354):
# delete this module once vLLM's decode_opencv reads each clip once; the
# source pins in its tests fail when any of the three upstream functions changes.

# The upstream functions this module reproduces or relies on; the tests pin
# their sources.
UPSTREAM_DECODE_OPENCV = opencv.decode_opencv
UPSTREAM_GET_VIDEO_METADATA = opencv.OpenCVVideoBackendMixin.get_video_metadata
UPSTREAM_READ_FRAMES_NO_RECOVERY = (
    opencv.OpenCVVideoBackendMixin._read_frames_no_recovery
)


class _TimedCapture:
    """A capture that records each decoded frame's timestamp in ms."""

    def __init__(self, cap: Any) -> None:
        self._cap = cap
        self.msec: list[float] = []

    def grab(self) -> bool:
        ok = self._cap.grab()
        if ok:
            self.msec.append(self._cap.get(opencv.cv2.CAP_PROP_POS_MSEC))
        return ok

    def read(self) -> tuple[bool, Any]:
        ok, frame = self._cap.read()
        if ok:
            self.msec.append(self._cap.get(opencv.cv2.CAP_PROP_POS_MSEC))
        return ok, frame

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cap, name)


def _on_fps_grid(msec: list[float], fps: float) -> bool:
    """Whether OpenCV places every frame at its index: its frame number from a
    timestamp (`dts_to_frame_number`), less the first frame's, is the index."""

    def frame_number(ms: float) -> int:
        return int(fps * ms / 1000 + 0.5)

    first = frame_number(msec[0])
    return all(frame_number(ms) - first == k for k, ms in enumerate(msec))


def decode_opencv(
    loader_cls: Any,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    frame_recovery: bool = False,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    cv2 = opencv.cv2
    mixin = opencv.OpenCVVideoBackendMixin
    cap = mixin.open_video_capture(data)
    check_frame_pixel_limit(
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    total_frames_num = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    metadata: VideoSourceMetadata | None = None
    if total_frames_num > 0 and original_fps > 0 and not frame_recovery:
        source = loader_cls._prepare_source(
            VideoSourceMetadata(
                total_frames_num=total_frames_num,
                original_fps=original_fps,
                duration=total_frames_num / original_fps,
            )
        )
        frame_idx = loader_cls.compute_frames_index_to_sample(
            source=source, target=target, **sampling_kwargs
        )
        if frame_idx and max(frame_idx) == total_frames_num - 1:
            timed = _TimedCapture(cap)
            frames, valid = loader_cls.read_frames(
                timed, frame_idx, total_frames_num=total_frames_num
            )
            if (
                valid == sorted(set(frame_idx))
                and len(timed.msec) == total_frames_num
                and _on_fps_grid(timed.msec, original_fps)
            ):
                return frames, source, frame_idx, valid
            # Upstream samples and reads the same frames unless its check
            # lowers the count.
            metadata = mixin.get_video_metadata(data)
            if metadata.total_frames_num == total_frames_num:
                return frames, source, frame_idx, valid
            opencv.logger.info(
                "Video header claims %d frames but fewer are presentable; "
                "re-reading with upstream's frame count.",
                total_frames_num,
            )
            # The stream has moved on; upstream reads from the first frame.
            cap = mixin.open_video_capture(data)
    source = loader_cls._prepare_source(metadata or mixin.get_video_metadata(data))
    frame_idx = loader_cls.compute_frames_index_to_sample(
        source=source, target=target, **sampling_kwargs
    )
    frames, valid = loader_cls.read_frames(
        cap,
        frame_idx,
        total_frames_num=source.total_frames_num,
        frame_recovery=frame_recovery,
    )
    return frames, source, frame_idx, valid


def patch_opencv_one_pass_decode() -> None:
    """Serve vLLM's OpenCV video decodes with the one-pass `decode_opencv`.

    `decode_video` looks the decoder up on the module at each call, so
    replacing the module attribute is enough. OpenCV reads its thread count
    at each capture's open.
    """
    os.environ.setdefault(
        "OPENCV_FFMPEG_THREADS", str(min(16, torch_utils.available_cpu_count()))
    )
    opencv.decode_opencv = decode_opencv
