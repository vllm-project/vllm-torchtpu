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
"""On a TPU: the cut op's compiled-runner call (mk_program._FastCall) against
the eager kernel call on a 933-operand kernel, the cut op's operand count:
the same outputs, fresh operand values read on every call, and the host time
of the call plus the compiled launch that consumes its output."""

import statistics
import time

import pytest
import torch

pytestmark = pytest.mark.tpu_test

N_OPERANDS = 933


def _kernel(*xs):
    import jax.numpy as jnp

    return (
        xs[0] + xs[1],
        xs[2] * 2.0,
        jnp.sum(xs[N_OPERANDS - 1], axis=0, keepdims=True),
    )


def _tpu():
    try:
        dev = torch.device("tpu")
        torch.zeros(1, device=dev).cpu()
        return dev
    except Exception as e:  # noqa: BLE001 - no TPU device in this process
        pytest.skip(f"no TPU device: {e!r}")


def _eager_call(cal, pallas_impl, xs):
    """The kernel call as the eager path makes it after its first call: the
    registered kernel with the fingerprint and output shapes keyed for xs."""
    key = pallas_impl._get_kernel_invocation_key(cal.trace_key, xs, {}, ())
    shapes, tree = cal.output_shapes[key]
    fp = cal.kernel_key_to_mlir_fingerprint[key]

    def call(*args):
        return tree.unflatten(
            pallas_impl.tpu_torch_pallas.call_custom_kernel(
                cal.name,
                fp,
                inputs=list(args),
                output_shapes=shapes,
                donate_argnums=[],
                device_assignment=[],
            )
        )

    return call


def test_runner_call_matches_the_eager_call():
    dev = _tpu()
    from torch_tpu._internal.pallas import pallas as pallas_impl

    from vllm_torchtpu.runner import mk_program as MP

    gen = torch.Generator().manual_seed(0)
    xs = [torch.randn(16, 128, generator=gen).to(dev) for _ in range(N_OPERANDS)]
    eager = pallas_impl.custom_jax_kernel(
        _kernel, name="mk_fast_call_probe_eager", warn_deprecated=False
    )
    bound = pallas_impl.custom_jax_kernel(
        _kernel, name="mk_fast_call_probe_run", warn_deprecated=False
    )
    first = [t.cpu() for t in eager(*xs)]
    call = _eager_call(eager, pallas_impl, xs)
    fc = MP._FastCall(bound, pallas_impl)
    got = [t.cpu() for t in fc(*xs)]
    assert len(got) == 3
    assert all(torch.equal(a, b) for a, b in zip(first, got))

    # A later call reads the operands' current values.
    xs[0].add_(1.0)
    xs[N_OPERANDS - 1].mul_(3.0)
    want = [t.cpu() for t in call(*xs)]
    got = [t.cpu() for t in fc(*xs)]
    assert all(torch.equal(a, b) for a, b in zip(want, got))
    assert not torch.equal(want[0], first[0])

    g = torch.compile(
        lambda t: t * 2.0 + 1.0, backend="tpu", fullgraph=True, dynamic=False
    )

    def host_us(op, n=80):
        for _ in range(5):
            y = g(op(*xs)[0])
        y.cpu()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            y = g(op(*xs)[0])
            ts.append(time.perf_counter() - t0)
        y.cpu()
        return statistics.median(ts) * 1e6

    eager_us = [host_us(call), host_us(call)]
    run_us = [host_us(fc), host_us(fc)]
    print(
        f"MK_FAST_CALL_PROBE operands {N_OPERANDS}: host us a call + compiled "
        f"launch, eager {eager_us[0]:.0f} / {eager_us[1]:.0f}, runner "
        f"{run_us[0]:.0f} / {run_us[1]:.0f}"
    )
    y_eager = g(call(*xs)[0]).cpu()
    y_run = g(fc(*xs)[0]).cpu()
    assert torch.equal(y_eager, y_run)
