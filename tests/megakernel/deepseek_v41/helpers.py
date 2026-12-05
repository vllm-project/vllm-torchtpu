# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How the kernel tests run: compiled on a TPU, Pallas interpret mode elsewhere."""

import jax
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh


def interpreting() -> bool:
    return jax.devices()[0].platform != "tpu"


def tpu_only(reason: str) -> None:
    """Skip the test unless it runs compiled on a TPU."""
    if interpreting():
        pytest.skip(reason)


def interpret_params(**options):
    """A kernel call's ``interpret`` argument: None (compiled) on a TPU, else
    ``pltpu.InterpretParams(**options)``."""
    return pltpu.InterpretParams(**options) if interpreting() else None


def rank_mesh(ranks: int = 8) -> Mesh:
    """A one-axis ``("x",)`` mesh of the first ``ranks`` devices by id; skips
    the test when there are fewer."""
    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) < ranks:
        pytest.skip(f"needs {ranks} devices")
    return Mesh(np.array(devices[:ranks]), ("x",))
