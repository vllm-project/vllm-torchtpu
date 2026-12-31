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
"""Pallas TPU kernels on a host with no TPU: traced for a v6e, or run in the
Pallas interpreter."""

import contextlib

import jax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh


def v6e_mesh() -> AbstractMesh:
    """An abstract mesh of one v6e, to trace or lower for on any host."""
    return AbstractMesh((), (), abstract_device=AbstractDevice("TPU v6e", 1, "tpu"))


def v6e_device():
    """A v6e as the device to trace for: under it `pltpu.get_tpu_info()`
    answers with a v6e's sizes on any host."""
    return use_abstract_mesh(v6e_mesh())


@contextlib.contextmanager
def v6e_interpreter():
    """Under it a Pallas TPU kernel runs in the interpreter, sized for a
    v6e."""
    with v6e_device(), pltpu.force_tpu_interpret_mode():
        yield


def v6e_off_tpu():
    """Off a TPU, trace for a v6e (as `v6e_device`); on a TPU, change
    nothing. For a test whose kernel runs compiled on a TPU and, off one,
    in the interpreter the test asks for, sized for a v6e."""
    if jax.default_backend() == "tpu":
        return contextlib.nullcontext()
    return v6e_device()
