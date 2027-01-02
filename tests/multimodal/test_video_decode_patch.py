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
"""The one-pass OpenCV decode returns upstream's frames and metadata."""

import fractions
import functools
import hashlib
import inspect
import io
import weakref

import av
import cv2
import numpy as np
import pytest
from vllm.multimodal.video import (
    Glm5NextVideoBackend,
    Qwen2VLVideoBackend,
    Qwen3VLVideoBackend,
    VideoBackend,
)
from vllm.multimodal.video_decoders import opencv
from vllm.multimodal.video_decoders.base import VideoTargetMetadata
from vllm.utils import torch_utils

from vllm_torchtpu.multimodal import video_decode_patch

PINNED_SOURCE_HASHES = {
    "decode_opencv": (
        "8085f63a4a3efacb099d0320e41a160eb601f848139c3d70a9f99ffa1b5b8efd"
    ),
    "open_video_capture": (
        "5b14dd5a610ba31df88091fe507ee3fe191e07384b6baa10f8d8816737bdd0d9"
    ),
    "get_video_metadata": (
        "434a725a22ba9117e602bd8517834666f41c522c5c25d062c5c4d6686b312901"
    ),
    "_read_frames_no_recovery": (
        "43166692aa75a2c3441a5747f569a531bde17eb04854a69e0a0a5982df5bb974"
    ),
    "charge_sampled_frames": (
        "87018afa13a6d916ddea6cdce4c2b4970d56d20257343c02a4d486fe15da8080"
    ),
}


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("decode_opencv", video_decode_patch.UPSTREAM_DECODE_OPENCV),
        ("open_video_capture", video_decode_patch.UPSTREAM_OPEN_VIDEO_CAPTURE),
        ("get_video_metadata", video_decode_patch.UPSTREAM_GET_VIDEO_METADATA),
        (
            "_read_frames_no_recovery",
            video_decode_patch.UPSTREAM_READ_FRAMES_NO_RECOVERY,
        ),
        ("charge_sampled_frames", video_decode_patch.UPSTREAM_CHARGE_SAMPLED_FRAMES),
    ],
)
def test_upstream_sources_unchanged(name, fn):
    """Fail when upstream changes what the decode patch reproduces or relies on."""
    digest = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    assert digest == PINNED_SOURCE_HASHES[name], (
        f"Upstream {name} has drifted; re-sync "
        "src/vllm_torchtpu/multimodal/video_decode_patch.py."
    )


def _frames(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (48, 64, 3), dtype=np.uint8) for _ in range(n)]


def _clip(tmp_path, fourcc: str, ext: str, keep: float = 1.0) -> bytes:
    """30 random 64x48 frames at 10 fps; `keep` < 1 truncates the file, which
    leaves an AVI header that still claims all 30 frames."""
    path = tmp_path / f"clip.{ext}"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 10.0, (64, 48))
    for frame in _frames(30):
        writer.write(frame)
    writer.release()
    data = path.read_bytes()
    return data[: int(len(data) * keep)]


def _vfr_clip(tmp_path, pts_ms: list[int], container_format: str = "mp4") -> bytes:
    """30 H.264 frames presented at `pts_ms`."""
    del tmp_path
    ms = fractions.Fraction(1, 1000)
    out = io.BytesIO()
    with av.open(out, "w", format=container_format) as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        # The muxer rewrites the stream's time base once it writes the header.
        stream.time_base = stream.codec_context.time_base = ms
        stream.codec_context.options = {"bf": "0"}
        for pts, rgb in zip(pts_ms, _frames(30), strict=True):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = pts
            frame.time_base = ms
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return out.getvalue()


def _count_calls(monkeypatch, owner, name) -> list[None]:
    """Wrap `owner.name` to append to the returned list at each call, keeping
    no arguments alive."""
    fn, calls = getattr(owner, name), []

    def counted(*args, **kwargs):
        calls.append(None)
        return fn(*args, **kwargs)

    monkeypatch.setattr(owner, name, staticmethod(counted))
    return calls


class _Capture:
    """A capture that can be referenced weakly."""

    def __init__(self, cap):
        self._cap = cap

    def __getattr__(self, name):
        return getattr(self._cap, name)


@pytest.mark.parametrize(
    ("make", "one_pass", "reread"),
    [
        # Inter-coded frames, honest header.
        (functools.partial(_clip, fourcc="mp4v", ext="mp4"), True, False),
        # The header over-counts: 30 claimed, 14 left.
        (functools.partial(_clip, fourcc="MJPG", ext="avi", keep=0.5), False, True),
        # 10 fps for 2 s, then 2 fps: the average rate places the late frames
        # before their real positions, and upstream's check lowers 30 to 19.
        (
            functools.partial(
                _vfr_clip,
                pts_ms=[100 * i for i in range(20)]
                + [2000 + 500 * i for i in range(10)],
            ),
            False,
            True,
        ),
        # 5 fps, then 50 fps: off the grid, but upstream's check keeps 30.
        (
            functools.partial(
                _vfr_clip,
                pts_ms=[200 * i for i in range(20)]
                + [4000 + 20 * i for i in range(10)],
            ),
            False,
            False,
        ),
        # A raw H.264 stream has no frame count: upstream counts the frames.
        (
            functools.partial(
                _vfr_clip,
                pts_ms=[100 * i for i in range(30)],
                container_format="h264",
            ),
            False,
            False,
        ),
    ],
    ids=["honest", "over-count", "vfr-lowered", "vfr-kept", "no-count"],
)
@pytest.mark.parametrize(
    ("loader", "target", "ends_at_last"),
    [
        (Qwen3VLVideoBackend, VideoTargetMetadata(-1, 2, 300), True),
        (VideoBackend, VideoTargetMetadata(8, -1, 300), True),
        # Seeks to its first frame, then reads with cap.read().
        (Glm5NextVideoBackend, VideoTargetMetadata(-1, 2, 300), True),
        # Samples 0, 5, ..., 25 of 30: nothing is read before upstream's path.
        (Qwen2VLVideoBackend, VideoTargetMetadata(-1, 2, 300), False),
    ],
)
@pytest.mark.parametrize("frame_recovery", [False, True])
@pytest.mark.parametrize("enabled", [False, True], ids=["default", "one-pass"])
def test_one_pass_decode_matches_upstream(
    tmp_path,
    monkeypatch,
    enabled,
    make,
    one_pass,
    reread,
    loader,
    target,
    ends_at_last,
    frame_recovery,
):
    if enabled:
        monkeypatch.setenv("VLLM_TPU_ONE_PASS_VIDEO_DECODE", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_ONE_PASS_VIDEO_DECODE", raising=False)
    data = make(tmp_path)
    upstream_charges: list[tuple[int, int, int]] = []
    orig_upstream_charge = opencv.charge_sampled_frames

    def spy_upstream_charge(num_frames: int, width: int, height: int) -> None:
        upstream_charges.append((num_frames, width, height))
        orig_upstream_charge(num_frames, width, height)

    monkeypatch.setattr(opencv, "charge_sampled_frames", spy_upstream_charge)
    want_frames, want_source, want_idx, want_valid = (
        video_decode_patch.UPSTREAM_DECODE_OPENCV(
            loader, data, target, {}, frame_recovery=frame_recovery
        )
    )
    monkeypatch.setattr(opencv, "charge_sampled_frames", orig_upstream_charge)
    patched_charges: list[tuple[int, int, int]] = []
    orig_patched_charge = video_decode_patch.charge_sampled_frames

    def spy_patched_charge(num_frames: int, width: int, height: int) -> None:
        patched_charges.append((num_frames, width, height))
        orig_patched_charge(num_frames, width, height)

    monkeypatch.setattr(video_decode_patch, "charge_sampled_frames", spy_patched_charge)
    metadata = _count_calls(
        monkeypatch, opencv.OpenCVVideoBackendMixin, "get_video_metadata"
    )
    read_frames = _count_calls(monkeypatch, loader, "read_frames")
    open_capture, opened = video_decode_patch.open_video_capture, []

    def open_one(data):
        # A capture is dropped, which closes it, before the next one opens.
        assert all(ref() is None for ref in opened)
        cap = _Capture(open_capture(data))
        opened.append(weakref.ref(cap))
        return cap

    monkeypatch.setattr(video_decode_patch, "open_video_capture", open_one)
    frames, source, idx, valid = video_decode_patch.decode_opencv(
        loader, data, target, {}, frame_recovery=frame_recovery
    )
    assert np.array_equal(frames, want_frames)
    assert (source, idx, valid) == (want_source, want_idx, want_valid)
    # With the flag and without frame recovery, samples that end at the
    # header's last frame are read on the first stream: an honest header then
    # skips upstream's seek-to-end check, which otherwise runs after the read
    # and has the frames read again when it lowers the count. Otherwise the
    # decode takes upstream's path.
    reads_first = enabled and ends_at_last and not frame_recovery
    assert bool(metadata) is not (one_pass and reads_first)
    assert len(read_frames) == 1 + (reread and reads_first)
    # Each read gets its own capture, opened with the bounded thread count.
    assert len(opened) == len(read_frames)
    # Verify sampled-frame budget charging: total frames charged matches
    # upstream whenever there is no re-read, and on a re-read the delta path
    # never double-charges frames already billed on the first pass.
    upstream_total = sum(n for n, _, _ in upstream_charges)
    patched_total = sum(n for n, _, _ in patched_charges)
    assert patched_charges, "decode_opencv must charge sampled frames"
    if reread and reads_first:
        assert patched_total >= upstream_total
        assert len(patched_charges) == 1
    else:
        assert patched_total == upstream_total
        assert [(w, h) for _, w, h in patched_charges] == [
            (w, h) for _, w, h in upstream_charges
        ]


# The CPUs this process may use, an operator's FFmpeg thread count, and the
# thread count captures open with.
@pytest.mark.parametrize(
    ("cpus", "preset", "threads"),
    [(8, None, 8), (224, None, 16), (224, "4", 4)],
)
def test_installed_decode_serves_vllm_loader(
    tmp_path, monkeypatch, cpus, preset, threads
):
    """vLLM's loader reaches the one-pass decode once the patch is installed,
    and captures open with FFmpeg at its decoder cap within the CPU quota
    unless the operator set the thread count."""
    data = _clip(tmp_path, "mp4v", "mp4")
    # Restored after the test. An earlier test's platform activation may have
    # installed the patch already.
    monkeypatch.setattr(
        opencv, "decode_opencv", video_decode_patch.UPSTREAM_DECODE_OPENCV
    )
    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: cpus)
    monkeypatch.setenv("VLLM_TPU_ONE_PASS_VIDEO_DECODE", "1")
    if preset is None:
        monkeypatch.delenv("OPENCV_FFMPEG_THREADS", raising=False)
    else:
        monkeypatch.setenv("OPENCV_FFMPEG_THREADS", preset)
    want_frames, want_metadata = Qwen3VLVideoBackend.load_bytes(data, fps=2)
    video_decode_patch.patch_opencv_one_pass_decode()
    metadata = _count_calls(
        monkeypatch, opencv.OpenCVVideoBackendMixin, "get_video_metadata"
    )
    frames, got_metadata = Qwen3VLVideoBackend.load_bytes(data, fps=2)
    assert np.array_equal(frames, want_frames)
    assert got_metadata == want_metadata
    assert not metadata
    cap = video_decode_patch.open_video_capture(data)
    assert cap.get(cv2.CAP_PROP_N_THREADS) == threads


def test_one_pass_decode_falls_back_when_overcount_exceeds_budget(
    tmp_path, monkeypatch
):
    """A header over-count that exceeds the decode-byte budget on pass 1 falls
    through to upstream metadata counting without falsely rejecting the clip."""
    monkeypatch.setenv("VLLM_TPU_ONE_PASS_VIDEO_DECODE", "1")
    data = _clip(tmp_path, "MJPG", "avi", keep=0.5)
    target = VideoTargetMetadata(-1, 2, 300)
    want_frames, want_source, want_idx, want_valid = (
        video_decode_patch.UPSTREAM_DECODE_OPENCV(Qwen3VLVideoBackend, data, target, {})
    )
    want_count = len(set(want_idx))
    charges: list[int] = []

    def capped_charge(num_frames: int, width: int, height: int) -> None:
        del width, height
        if num_frames > want_count:
            raise ValueError("decode budget exceeded")
        charges.append(num_frames)

    monkeypatch.setattr(video_decode_patch, "charge_sampled_frames", capped_charge)
    read_frames = _count_calls(monkeypatch, Qwen3VLVideoBackend, "read_frames")

    frames, source, idx, valid = video_decode_patch.decode_opencv(
        Qwen3VLVideoBackend, data, target, {}
    )
    assert np.array_equal(frames, want_frames)
    assert (source, idx, valid) == (want_source, want_idx, want_valid)
    assert charges == [want_count]
    assert len(read_frames) == 1
