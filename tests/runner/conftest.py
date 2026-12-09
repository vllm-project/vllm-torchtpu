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
import pytest


@pytest.fixture(autouse=True)
def mk_engine_ranks(request, monkeypatch):
    """The megakernel program's tests run its op as one rank of a 16-rank
    engine (TP16, the DCP16 decode): the program counts its mesh, row shares
    and flag rows over the TP group's world size (mk_program.tp_ranks). A test
    that names its own group (the tensor_parallel_group fixture) overrides it."""
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_mk_"):
        return
    import vllm.distributed as vd

    monkeypatch.setattr(vd, "get_tensor_model_parallel_world_size", lambda: 16)


@pytest.fixture(autouse=True)
def mk_compose_root(request, monkeypatch):
    """The megakernel program's tests keep the compose cache (mk_compose) in
    the test's own folder: a bind never reads or writes the host's
    VLLM_CACHE_ROOT. A test that sets its own root overrides it."""
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_mk_"):
        return
    from vllm_torchtpu.runner import mk_compose

    root = str(request.getfixturevalue("tmp_path") / "vllm-cache")
    monkeypatch.setattr(mk_compose, "cache_root", lambda: root)
