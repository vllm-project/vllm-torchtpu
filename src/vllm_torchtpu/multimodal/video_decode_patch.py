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

- `decode_opencv` returns upstream's frames, source metadata and indices for
  every clip. With VLLM_TPU_ONE_PASS_VIDEO_DECODE it reads the clip once when
  that provably gives them; otherwise the decode is upstream's.
- One read holds when the sampled indices end at the header's last frame,
  every frame up to it decodes, and every frame's timestamp sits on the grid
  of the average frame rate: upstream's seek-to-end check cannot then lower
  the header's frame count.
- Otherwise upstream's check runs after the read, and the clip is read again
  only if the check lowers the count. Without a header count or frame rate,
  for other indices, or with frame recovery, the decode is upstream's.
- Captures open with FFmpeg's decoder and frame converter at
  `host_parallel.threads(16)` (OpenCV's decoder cap) unless
  OPENCV_FFMPEG_THREADS is set; otherwise OpenCV gives the converter every CPU.
"""

from __future__ import annotations

import io
from typing import Any

import numpy.typing as npt
from vllm.multimodal.video_decoders import opencv
from vllm.multimodal.video_decoders.base import (
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_sampled_frames,
    check_frame_pixel_limit,
)

from vllm_torchtpu import envs
from vllm_torchtpu.multimodal import host_parallel

# TODO(https://github.com/vllm-project/vllm/issues/74354):
# delete this module once vLLM's decode_opencv reads each clip once; the
# source pins in its tests fail when any of the upstream functions changes.

# The upstream functions this module reproduces or relies on; the tests pin
# their sources.
UPSTREAM_DECODE_OPENCV = opencv.decode_opencv
UPSTREAM_OPEN_VIDEO_CAPTURE = opencv.OpenCVVideoBackendMixin.open_video_capture
UPSTREAM_GET_VIDEO_METADATA = opencv.OpenCVVideoBackendMixin.get_video_metadata
UPSTREAM_READ_FRAMES_NO_RECOVERY = (
    opencv.OpenCVVideoBackendMixin._read_frames_no_recovery
)
UPSTREAM_CHARGE_SAMPLED_FRAMES = charge_sampled_frames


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


def open_video_capture(data: bytes) -> Any:
    """Upstream's `OpenCVVideoBackendMixin.open_video_capture`, with FFmpeg's
    thread count set unless the operator set OPENCV_FFMPEG_THREADS."""
    cv2 = opencv.cv2
    params = (
        []
        if envs.OPENCV_FFMPEG_THREADS
        else [cv2.CAP_PROP_N_THREADS, host_parallel.threads(16)]
    )
    # The stubs omit the file-like source upstream passes.
    # pyrefly: ignore[no-matching-overload]
    cap = cv2.VideoCapture(
        io.BytesIO(data), opencv.OpenCVVideoBackendMixin.get_cv2_video_api(), params
    )
    if not cap.isOpened():
        raise ValueError("Could not open video stream")
    return cap


def decode_opencv(
    loader_cls: Any,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    frame_recovery: bool = False,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    """Adapted from `vllm.multimodal.video_decoders.opencv.decode_opencv` of
    vLLM 0.35.0, a drop-in with its signature and results. Deltas: captures
    open through `open_video_capture`, and with VLLM_TPU_ONE_PASS_VIDEO_DECODE the
    sampled frames are read before `get_video_metadata`, which runs only when
    the read cannot show that the header's frame count holds."""
    cv2 = opencv.cv2
    mixin = opencv.OpenCVVideoBackendMixin
    cap = open_video_capture(data)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    check_frame_pixel_limit(width, height)
    total_frames_num = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    metadata: VideoSourceMetadata | None = None
    charged_frames = 0
    if (
        envs.VLLM_TPU_ONE_PASS_VIDEO_DECODE
        and total_frames_num > 0
        and original_fps > 0
        and not frame_recovery
    ):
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
            n_sampled = len(set(frame_idx))
            try:
                charge_sampled_frames(n_sampled, width, height)
            except ValueError:
                pass
            else:
                charged_frames = n_sampled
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
                # lowers the count. Dropping the capture closes it; `release()`
                # segfaults on a capture of a temporary BytesIO (OpenCV 5.1).
                del cap, timed
                metadata = mixin.get_video_metadata(data)
                if metadata.total_frames_num == total_frames_num:
                    return frames, source, frame_idx, valid
                del frames, valid
                opencv.logger.info(
                    "Video header claims %d frames but fewer are presentable; "
                    "re-reading with upstream's frame count.",
                    total_frames_num,
                )
                # Upstream reads from the first frame.
                cap = open_video_capture(data)
    source = loader_cls._prepare_source(
        metadata or mixin.get_video_metadata(data, cap=cap)
    )
    frame_idx = loader_cls.compute_frames_index_to_sample(
        source=source, target=target, **sampling_kwargs
    )
    delta_frames = len(set(frame_idx)) - charged_frames
    if delta_frames > 0:
        charge_sampled_frames(delta_frames, width, height)
    frames, valid = loader_cls.read_frames(
        cap,
        frame_idx,
        total_frames_num=source.total_frames_num,
        frame_recovery=frame_recovery,
    )
    return frames, source, frame_idx, valid


def patch_opencv_one_pass_decode() -> None:
    """Serve vLLM's OpenCV video decodes with `decode_opencv`.

    `decode_video` looks the decoder up on the module at each call, so
    replacing the module attribute is enough.
    """
    opencv.decode_opencv = decode_opencv
