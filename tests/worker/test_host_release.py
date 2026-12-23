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
"""Tests for worker.host_release telemetry and post-warmup cache file drop."""

import os

import pytest

from vllm_torchtpu.worker import host_release


class FakeTcmalloc:
    def __init__(self, props: dict[str, int]):
        self.props = props

    def MallocExtension_GetNumericProperty(self, prop, ref):  # noqa: N802
        name = prop.decode()
        if name not in self.props:
            return 0
        ref._obj.value = self.props[name]
        return 1


def test_switches_read_the_env(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_WARMUP_HOST_RELEASE", raising=False)
    monkeypatch.delenv("VLLM_TPU_WARMUP_DROP_FILES", raising=False)
    assert not host_release.enabled()
    assert host_release.drop_dirs() == []
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "1")
    monkeypatch.setenv("VLLM_TPU_WARMUP_DROP_FILES", "/a: /b/c ::")
    assert host_release.enabled()
    assert host_release.drop_dirs() == ["/a", "/b/c"]


def test_allocator_stats_reads_tcmalloc_and_skips_missing():
    gib = 1 << 30
    fake = FakeTcmalloc(
        {
            "generic.current_allocated_bytes": 3 * gib,
            "tcmalloc.pageheap_free_bytes": gib,
        }
    )
    assert host_release.allocator_stats(fake) == {"in_use": 3.0, "pageheap_free": 1.0}
    assert host_release.allocator_stats(object()) == {}


def test_drop_files_keeps_locks_symlinks_and_counts_hard_links_once(tmp_path):
    cc = tmp_path / "cc"
    t3 = cc / "tier3_cache" / "ab"
    t3.mkdir(parents=True)
    t2 = tmp_path / "torch_tpu_cache"
    t2.mkdir()
    (t3 / "entry.bin").write_bytes(b"x" * 8192)
    os.link(t3 / "entry.bin", t2 / "entry.bin")
    (t3 / "entry.lock").write_bytes(b"")
    (cc / "solo.bin").write_bytes(b"y" * 4096)
    os.symlink(cc / "solo.bin", cc / "link.bin")
    files, nbytes = host_release.drop_files(
        [str(cc), str(t2), str(tmp_path / "missing")]
    )
    assert files == 3
    assert 8192 + 4096 <= nbytes < 2 * (8192 + 4096) + 16384
    assert (t3 / "entry.lock").exists()
    assert t3.is_dir() and t2.is_dir()
    assert not (t3 / "entry.bin").exists() and not (t2 / "entry.bin").exists()
    assert os.path.islink(cc / "link.bin")


def test_after_load_invokes_release():
    calls: list[str] = []
    host_release.after_load(
        0, release=lambda: calls.append("release"), process=object()
    )
    assert calls == ["release"]


@pytest.mark.parametrize("local_rank", [0, 1])
def test_after_warmup_orders_cleanup_and_drops_on_local_rank0(
    monkeypatch, tmp_path, local_rank
):
    monkeypatch.setenv("VLLM_TPU_WARMUP_DROP_FILES", str(tmp_path))
    (tmp_path / "f").write_bytes(b"z")
    calls: list[str] = []
    host_release.after_warmup(
        local_rank,
        local_rank,
        clear_artifacts=lambda: calls.append("clear"),
        drop_refs=lambda: calls.append("drop"),
        freeze=lambda: calls.append("freeze"),
        release=lambda: calls.append("release"),
        barrier=lambda: calls.append("barrier"),
        process=object(),
    )
    assert calls == ["clear", "drop", "freeze", "release", "barrier"]
    assert (tmp_path / "f").exists() == (local_rank != 0)


def test_after_warmup_without_dirs_skips_barrier(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_WARMUP_DROP_FILES", raising=False)
    calls: list[str] = []
    host_release.after_warmup(
        0,
        0,
        clear_artifacts=lambda: calls.append("clear"),
        drop_refs=lambda: calls.append("drop"),
        freeze=lambda: calls.append("freeze"),
        release=lambda: calls.append("release"),
        barrier=lambda: calls.append("barrier"),
        process=object(),
    )
    assert calls == ["clear", "drop", "freeze", "release"]
