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
"""SparseCore pushes waited by their source read (``kernels.sparse_core.push``).

Under a jax whose ``make_async_copy`` takes ``src_sem`` (0.12 and later) a push
carries its semaphore as the source semaphore and waits with ``wait_read()``;
under an older jax it is the plain copy waited with ``wait()``, the same body
as before. The gather's output rows and the top-k row writes go through it.
"""

import pathlib

import pytest

from vllm_torchtpu.kernels.sparse_core import push

SRC = pathlib.Path(push.__file__).resolve().parents[1]


class _Copy:
    def __init__(self, log, args, kwargs):
        self.log = log
        log.append(("make", args, kwargs))

    def start(self):
        self.log.append(("start",))

    def wait(self):
        self.log.append(("wait",))

    def wait_read(self):
        self.log.append(("wait_read",))


@pytest.fixture
def log(monkeypatch):
    calls = []
    monkeypatch.setattr(
        push.pltpu,
        "make_async_copy",
        lambda *a, **k: _Copy(calls, a, k),
        raising=False,
    )
    return calls


def test_read_form_push_signals_the_source_semaphore_and_waits_the_read(
    monkeypatch, log
):
    monkeypatch.setattr(push, "read_form", lambda: True)
    cp = push.Push("src", "dst", "sem")
    cp.start()
    cp.wait()
    assert log == [
        ("make", ("src", "dst"), {"src_sem": "sem"}),
        ("start",),
        ("wait_read",),
    ]


def test_older_jax_push_is_the_plain_copy_and_wait(monkeypatch, log):
    monkeypatch.setattr(push, "read_form", lambda: False)
    cp = push.Push("src", "dst", "sem")
    cp.start()
    cp.wait()
    assert log == [("make", ("src", "dst", "sem"), {}), ("start",), ("wait",)]


def test_sync_push_runs_one_scoped_semaphore_under_the_read_form(monkeypatch, log):
    monkeypatch.setattr(push, "read_form", lambda: True)
    scoped = []

    def run_scoped(fn, sem_type):
        scoped.append(sem_type)
        return fn("scoped_sem")

    monkeypatch.setattr(push.pl, "run_scoped", run_scoped)
    push.sync_push("src", "dst")
    assert len(scoped) == 1
    assert log == [
        ("make", ("src", "dst"), {"src_sem": "scoped_sem"}),
        ("start",),
        ("wait_read",),
    ]


def test_sync_push_is_sync_copy_under_older_jax(monkeypatch, log):
    monkeypatch.setattr(push, "read_form", lambda: False)
    copied = []
    monkeypatch.setattr(push.pltpu, "sync_copy", lambda s, d: copied.append((s, d)))
    push.sync_push("src", "dst")
    assert copied == [("src", "dst")] and log == []


def test_pipeline_outputs_wait_the_read_only_where_jax_has_the_keyword(monkeypatch):
    def with_kw(body, *, grid, output_wait_read_only=False):
        del body, grid, output_wait_read_only

    def without_kw(body, *, grid):
        del body, grid

    monkeypatch.setattr(push.pltpu, "emit_pipeline", with_kw)
    assert push.pipeline_output_kwargs() == {"output_wait_read_only": True}
    monkeypatch.setattr(push.pltpu, "emit_pipeline", without_kw)
    assert push.pipeline_output_kwargs() == {}


def test_served_kernels_push_their_outputs_through_the_read_wait():
    gather = (SRC / "mla" / "sparse" / "native_sc_gather.py").read_text()
    body = gather[
        gather.index("def _kernel(") : gather.index("def window_cache_supported(")
    ]
    assert "copy = push.Push(\n                    nope_inputs[stream]," in body
    assert "**push.pipeline_output_kwargs()," in body
    topk = (SRC / "deepseek_v4" / "sparsecore_topk.py").read_text()
    assert (
        topk.count(
            "push.sync_push(rowbuf_vmem.at[pl.ds(0, k)], out_hbm.at[pl.ds(out_off, k)])"
        )
        == 2
    )
    assert (
        "pltpu.sync_copy(rowbuf_vmem.at[pl.ds(0, k)], out_hbm.at[pl.ds(out_off, k)])"
        not in topk
    )
