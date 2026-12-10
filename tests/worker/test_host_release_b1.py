# SPDX-License-Identifier: Apache-2.0
"""q38 exostier: VLLM_TPU_WARMUP_HOST_RELEASE and VLLM_TPU_WARMUP_DROP_FILES.

worker/host_release.py.

Run with Q38_FORM=b1 (the module exists only in _forms/b1); skipped otherwise.
"""

import ctypes
import os

import pytest

host_release = pytest.importorskip(
    "vllm_torchtpu.worker.host_release", reason="needs Q38_FORM=b1 (exostier)"
)


class FakeTcmalloc:
    def __init__(self, props):
        self.props = props
        self.released = 0

    def MallocExtension_GetNumericProperty(self, prop, ref):  # noqa: N802
        name = prop.decode()
        if name not in self.props:
            return 0
        ref._obj.value = self.props[name]
        return 1

    def MallocExtension_ReleaseFreeMemory(self):  # noqa: N802
        self.released += 1


class FakeGlibc:
    def __init__(self):
        self.trims = []

    def malloc_trim(self, pad):
        self.trims.append(pad)


def test_switches_read_the_env(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_WARMUP_HOST_RELEASE", raising=False)
    monkeypatch.delenv("VLLM_TPU_WARMUP_DROP_FILES", raising=False)
    assert not host_release.enabled()
    assert host_release.drop_dirs() == []
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "1")
    monkeypatch.setenv("VLLM_TPU_WARMUP_DROP_FILES", "/a: /b/c ::")
    assert host_release.enabled()
    assert host_release.drop_dirs() == ["/a", "/b/c"]
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "0")
    assert not host_release.enabled()


def test_allocator_stats_and_release_prefer_tcmalloc():
    gib = 1 << 30
    fake = FakeTcmalloc(
        {
            "generic.current_allocated_bytes": 3 * gib,
            "tcmalloc.pageheap_free_bytes": gib,
        }
    )
    stats = host_release.allocator_stats(fake)
    assert stats == {"in_use": 3.0, "pageheap_free": 1.0}
    assert host_release.release_free_heap(fake) == "tcmalloc"
    assert fake.released == 1
    glibc = FakeGlibc()
    assert host_release.allocator_stats(glibc) == {}
    assert host_release.release_free_heap(glibc) == "glibc"
    assert glibc.trims == [0]
    assert host_release.release_free_heap(object()) == "none"


def test_real_process_allocator_is_callable():
    # The VM's python has no tcmalloc preloaded: stats are empty, glibc trims.
    proc = ctypes.CDLL(None)
    if hasattr(proc, "MallocExtension_GetNumericProperty"):
        assert "in_use" in host_release.allocator_stats(proc)
    else:
        assert host_release.allocator_stats(proc) == {}
    assert host_release.release_free_heap(proc) in ("tcmalloc", "glibc")


def test_drop_files_keeps_locks_and_dirs_and_counts_hard_links_once(tmp_path):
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
    assert files == 3  # entry.bin twice (two links) and solo.bin; the symlink stays
    assert nbytes >= 8192 + 4096 and nbytes < 2 * (8192 + 4096) + 16384
    assert (t3 / "entry.lock").exists()
    assert t3.is_dir() and t2.is_dir()
    assert not (t3 / "entry.bin").exists() and not (t2 / "entry.bin").exists()
    assert os.path.islink(cc / "link.bin")


def test_drop_traced_module_refs():
    def aot_module_simplified():
        def forward():
            return 1

        return forward

    fwd = aot_module_simplified()
    fwd.zero_grad = object()
    fwd.named_parameters = object()
    fwd.keep = 1

    def other():
        return 2

    other.zero_grad = object()
    assert host_release.drop_traced_module_refs() >= 2
    assert not hasattr(fwd, "zero_grad") and not hasattr(fwd, "named_parameters")
    assert fwd.keep == 1
    assert hasattr(other, "zero_grad")


def test_after_warmup_off_only_freezes(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_TPU_WARMUP_HOST_RELEASE", raising=False)
    monkeypatch.setenv("VLLM_TPU_WARMUP_DROP_FILES", str(tmp_path))
    (tmp_path / "f").write_bytes(b"z")
    calls = []
    fake = FakeTcmalloc({})
    host_release.after_warmup(
        0, 0, lambda: calls.append("freeze"), lambda: calls.append("barrier"), fake
    )
    assert calls == ["freeze"]
    assert fake.released == 0
    assert (tmp_path / "f").exists()


@pytest.mark.parametrize("local_rank", [0, 1])
def test_after_warmup_on_frees_then_drops_on_local_rank0(
    monkeypatch, tmp_path, local_rank
):
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "1")
    monkeypatch.setenv("VLLM_TPU_WARMUP_DROP_FILES", str(tmp_path))
    (tmp_path / "f").write_bytes(b"z")
    calls = []
    fake = FakeTcmalloc({})
    host_release.after_warmup(
        local_rank,
        local_rank,
        lambda: calls.append("freeze"),
        lambda: calls.append("barrier"),
        fake,
    )
    assert calls == ["freeze", "barrier"]
    assert fake.released == 1
    assert (tmp_path / "f").exists() == (local_rank != 0)


def test_after_warmup_on_without_dirs_skips_the_barrier(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "1")
    monkeypatch.delenv("VLLM_TPU_WARMUP_DROP_FILES", raising=False)
    calls = []
    host_release.after_warmup(
        0,
        0,
        lambda: calls.append("freeze"),
        lambda: calls.append("barrier"),
        FakeTcmalloc({}),
    )
    assert calls == ["freeze"]


def test_after_load_off_does_nothing(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_WARMUP_HOST_RELEASE", raising=False)
    fake = FakeTcmalloc({})
    host_release.after_load(0, fake)
    assert fake.released == 0
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "1")
    host_release.after_load(0, fake)
    assert fake.released == 1


def test_stager_pool_cleared_only_when_on(monkeypatch):
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.model_loader_patches import ExpertParamStager

    stager = ExpertParamStager()
    stager._pool[((2, 2), torch.float32)] = [torch.empty(2, 2)]
    monkeypatch.delenv("VLLM_TPU_WARMUP_HOST_RELEASE", raising=False)
    stager.flush_all()
    assert stager._pool
    monkeypatch.setenv("VLLM_TPU_WARMUP_HOST_RELEASE", "1")
    stager.flush_all()
    assert not stager._pool
