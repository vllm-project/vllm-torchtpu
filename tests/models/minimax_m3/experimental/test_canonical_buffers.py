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
"""`canonical_buffers` (always on): after load, no
parameter or buffer handed to the compiled forward is a view or sits on a
storage of another shape."""

import torch
from torch import nn

from vllm_torchtpu.models.minimax_m3.experimental import canonical_buffers as cb


def _owns_buffer(t: torch.Tensor) -> bool:
    return cb.non_canonical_reason(t) is None


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = torch.arange(2 * 24 * 16, dtype=torch.uint8).reshape(2, 24 * 16)
        # A [N, 2] transpose of a [2, N] buffer (the xprof's u8[N,2]{0,1}).
        self.scale_t = nn.Parameter(base.t(), requires_grad=False)
        # unsqueeze view of a 3-D buffer.
        s3 = torch.randn(4, 8, 16)
        self.register_buffer("scale4d", s3.unsqueeze(2), persistent=False)
        # Narrow slice of a larger tensor (storage offset + foreign storage).
        big = torch.randn(32, 16, dtype=torch.bfloat16)
        self.w = nn.Parameter(big[8:24], requires_grad=False)
        # Already canonical.
        self.ok = nn.Parameter(torch.randn(8, 8), requires_grad=False)


def test_views_get_fresh_buffers_with_same_values() -> None:
    layer = _Layer()
    want = {n: t.detach().clone() for n, t in layer.named_parameters()}
    want.update({n: t.clone() for n, t in layer.named_buffers()})
    ok_before = layer.ok.data_ptr()
    params_before = {n: p for n, p in layer.named_parameters()}

    found = cb.canonicalize(layer, "t")

    assert {f.name for f in found if f.action == "replaced"} == {
        "scale_t",
        "scale4d",
        "w",
    }
    for n, t in list(layer.named_parameters()) + list(layer.named_buffers()):
        assert _owns_buffer(t), n
        assert t.shape == want[n].shape and t.dtype == want[n].dtype, n
        assert torch.equal(t, want[n]), n
    # Parameter objects are kept (only .data swapped); canonical ones untouched.
    for n, p in layer.named_parameters():
        assert p is params_before[n]
    assert layer.ok.data_ptr() == ok_before


def test_aliases_between_registered_tensors_are_kept() -> None:
    m = nn.Module()
    base = torch.randn(4, 6)
    m.register_buffer("a", base, persistent=False)
    m.register_buffer("b", base[:, :3], persistent=False)  # aliases `a`
    found = cb.canonicalize(m, "t")
    assert [(f.name, f.action) for f in found] == [("b", "aliased")]
    assert m.b.untyped_storage().data_ptr() == m.a.untyped_storage().data_ptr()


def test_shared_module_counted_once() -> None:
    inner = _Layer()
    outer = nn.Module()
    outer.x = inner
    outer.y = inner  # same module under two names
    found = cb.canonicalize(outer, "t")
    assert sum(f.action == "replaced" for f in found) == 3
    assert _owns_buffer(outer.y.scale4d) and outer.x.scale4d is outer.y.scale4d


def test_unreadable_storage_is_logged(monkeypatch):
    """A tensor type whose storage cannot be read skips the storage checks,
    and says so in the log."""
    seen = []
    monkeypatch.setattr(
        cb.logger, "warning_once", lambda msg, *args: seen.append(msg % args)
    )

    class NoStorage:
        def untyped_storage(self):
            raise RuntimeError("no storage")

    assert cb._storage_key(NoStorage()) is None
    assert len(seen) == 1 and "NoStorage" in seen[0] and "no storage" in seen[0]
    assert cb._storage_key(torch.zeros(4)) is not None
    assert len(seen) == 1
