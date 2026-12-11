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
"""TPU_FUSED_ADD_RMSNORM torch bridge: the OOT RMSNorm vs the incumbent.

The incumbent is upstream ``forward_native`` with the IR priority of
``fused_add_rms_norm`` set to ``native``, the provider whose rounding the
kernel follows. It runs eagerly and under ``torch.compile`` with its default
backend (Inductor). The default backend is not the TPU compiler backend that
serving uses, so the compiled reference is not the served graph.
``test_platform_priority_keeps_vllm_path`` covers the TPU platform's default
priority, where ``tpu`` comes first.

The tests install ``TpuRMSNorm`` with ``monkeypatch``, so the registration
does not outlive each test.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm import ir  # noqa: E402
from vllm.model_executor.custom_op import op_registry_oot  # noqa: E402
from vllm.model_executor.layers.layernorm import RMSNorm  # noqa: E402

from vllm_torchtpu.kernels.fused_add_rmsnorm_tuned_rows import (  # noqa: E402
    MIN_ROWS_WITH_RESIDUAL,
    TunedRowsKey,
)
from vllm_torchtpu.layers.adapter import rmsnorm as tpu_rmsnorm  # noqa: E402

pytestmark = pytest.mark.tpu_test

MAX_DIFF_FRACTION = 1e-3
HIDDEN = 6144
# Tuned smallest row count at hidden 6144 (bf16, TPU v7x).
MIN_ROWS = MIN_ROWS_WITH_RESIDUAL[TunedRowsKey(7, HIDDEN, "bfloat16")]


@pytest.fixture
def native_priority():
    with ir.ops.fused_add_rms_norm.set_priority(["native"]):
        yield


@pytest.fixture
def installed(vllm_config_context, monkeypatch, native_priority):
    """TpuRMSNorm installed for this test only, with the variable set."""
    monkeypatch.setattr(tpu_rmsnorm.envs, "TPU_FUSED_ADD_RMSNORM", True)
    monkeypatch.setitem(op_registry_oot, RMSNorm.__name__, tpu_rmsnorm.TpuRMSNorm)


def _bits_diff(a, b):
    return (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()


def _norm(hidden=HIDDEN, eps=1e-5):
    n = RMSNorm(hidden, eps=eps, dtype=torch.bfloat16)
    assert isinstance(n, tpu_rmsnorm.TpuRMSNorm)
    with torch.no_grad():
        n.weight.copy_(1 + 0.2 * torch.randn(hidden))
    return n.to("tpu")


def _inputs(shape):
    x = (0.7 * torch.randn(shape)).to(torch.bfloat16).to("tpu")
    r = (4 * torch.randn(shape)).to(torch.bfloat16).to("tpu")
    return x, r


def _assert_close(got, ref):
    assert torch.equal(got[1].cpu(), ref[1].cpu()), "residual must be bit-identical"
    d = _bits_diff(got[0].cpu(), ref[0].cpu())
    frac = (d > 0).float().mean().item()
    assert d.max().item() <= 2 and frac <= MAX_DIFF_FRACTION, (d.max().item(), frac)


# (2, 1024, 6144) runs the 3-D branch of forward, which flattens the leading
# dimensions to 2048 rows and restores the shape of the outputs.
@pytest.mark.parametrize(
    "shape", [(MIN_ROWS, HIDDEN), (4096, HIDDEN), (2, 1024, HIDDEN)]
)
def test_oot_forward_matches_compiled_native(installed, shape):
    torch.manual_seed(sum(shape))
    torch._dynamo.reset()
    n = _norm()
    x, r = _inputs(shape)
    assert n._use_pallas(x, r)
    got = n.forward(x, r)

    def native(a, b):
        return n.forward_native(a, b)

    compiled = torch.compile(native, fullgraph=True, dynamic=False)
    _assert_close(got, compiled(x.clone(), r.clone()))


@pytest.mark.parametrize("rows", [MIN_ROWS - 256, MIN_ROWS])
def test_forward_compiles_in_one_graph(installed, rows):
    """The served forward runs under torch.compile with fullgraph: the row
    branch, including the kernel's supports() check, must trace without a
    graph break. The tuned row count takes the kernel and 256 rows fewer take
    vLLM's path. Both match the eager forward: the residual bit for bit, the
    output within 2 bf16 ulp (the compiler may fuse vLLM's path differently
    from eager)."""
    torch.manual_seed(rows)
    torch._dynamo.reset()
    n = _norm()
    x, r = _inputs((rows, HIDDEN))
    assert n._use_pallas(x, r) == (rows >= MIN_ROWS)
    ref = n.forward(x.clone(), r.clone())

    def fwd(a, b):
        return n(a, b)

    got = torch.compile(fwd, fullgraph=True, dynamic=False)(x.clone(), r.clone())
    _assert_close(got, ref)


def test_oot_forward_matches_eager_native(installed):
    torch.manual_seed(3)
    n = _norm()
    x, r = _inputs((2048, HIDDEN))
    got = n.forward(x, r)
    _assert_close(got, n.forward_native(x.clone(), r.clone()))


def test_calls_outside_the_tuned_range_keep_upstream_path(installed):
    n = _norm()
    assert n._min_rows == MIN_ROWS

    def rows(num):
        return torch.randn(num, HIDDEN).to(torch.bfloat16).to("tpu")

    assert not n._use_pallas(rows(16), rows(16))
    assert not n._use_pallas(rows(MIN_ROWS - 256), rows(MIN_ROWS - 256))
    assert n._use_pallas(rows(MIN_ROWS), rows(MIN_ROWS))
    # No residual: the kernel does not gain there.
    assert not n._use_pallas(rows(4096), None)
    # 4384 is above the tuned count but not a multiple of the kernel's
    # 256-row block, so the kernel cannot take it.
    assert not n._use_pallas(rows(4384), rows(4384))
    # A strided slice (the q/kv latent norm pattern) is not taken either.
    wide = torch.randn(4096, HIDDEN + 512).to(torch.bfloat16).to("tpu")
    assert not n._use_pallas(wide[:, :HIDDEN], rows(4096))


@pytest.mark.parametrize("hidden", [512, 2048, 5120])
def test_hidden_without_tuned_rows_not_taken(installed, hidden):
    """512 and 2048 are below the sizes where the kernel gains; 5120 has no
    measured entry."""
    n = _norm(hidden=hidden)
    x = torch.randn(4096, hidden).to(torch.bfloat16).to("tpu")
    assert not n._pallas_ok and not n._use_pallas(x, x.clone())


def test_unset_variable_keeps_vllm_path(installed, monkeypatch):
    monkeypatch.setattr(tpu_rmsnorm.envs, "TPU_FUSED_ADD_RMSNORM", False)
    n = _norm()
    x, r = _inputs((4096, HIDDEN))
    assert not n._pallas_ok and not n._use_pallas(x, r)


def test_platform_priority_keeps_vllm_path(vllm_config_context, monkeypatch):
    """Under the TPU platform's default priority ``tpu`` rounds the norm, so
    the kernel, which rounds like ``native``, is not used."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    monkeypatch.setattr(tpu_rmsnorm.envs, "TPU_FUSED_ADD_RMSNORM", True)
    monkeypatch.setitem(op_registry_oot, RMSNorm.__name__, tpu_rmsnorm.TpuRMSNorm)
    priority = TpuPlatform.get_default_ir_op_priority(vllm_config=None)
    with ir.ops.fused_add_rms_norm.set_priority(priority.fused_add_rms_norm):
        n = _norm()
    x, r = _inputs((4096, HIDDEN))
    assert not n._pallas_ok and not n._use_pallas(x, r)


def test_register_installs_the_class_once(monkeypatch):
    monkeypatch.delitem(op_registry_oot, RMSNorm.__name__, raising=False)
    tpu_rmsnorm.register()
    tpu_rmsnorm.register()
    assert op_registry_oot[RMSNorm.__name__] is tpu_rmsnorm.TpuRMSNorm


def test_keep_upstream_path_pins_a_traced_once_model(installed):
    model = torch.nn.Sequential(_norm(), _norm())
    assert tpu_rmsnorm.keep_upstream_path(model) == 2
    x, r = _inputs((4096, HIDDEN))
    assert not any(m._use_pallas(x, r) for m in model)
