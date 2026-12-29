# SPDX-License-Identifier: Apache-2.0
"""TPU_SPARSECORE_RESIDENT_CODE turns SparseCore instruction overlays off
before libtpu loads."""

import os
import subprocess
import sys

import pytest

_FLAGS = ("--xla_sc_enable_tile_overlays", "--xla_sc_enable_scs_overlays")
_PRINT = (
    "import vllm_torchtpu.env_override, os; "
    "print(os.environ.get('LIBTPU_INIT_ARGS', ''))"
)


def _libtpu_args(**env):
    child = {k: v for k, v in os.environ.items() if k != "TPU_SPARSECORE_RESIDENT_CODE"}
    child.update(env, JAX_PLATFORMS="cpu", TPU_ACCELERATOR_TYPE="none")
    out = subprocess.run(
        [sys.executable, "-c", _PRINT],
        env=child,
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip().splitlines()[-1].split()


@pytest.mark.parametrize("value,expected", [("0", False), ("1", True)])
def test_switch_controls_flags(value, expected):
    args = _libtpu_args(TPU_SPARSECORE_RESIDENT_CODE=value, LIBTPU_INIT_ARGS="")
    for flag in _FLAGS:
        assert (f"{flag}=false" in args) is expected


def test_explicit_flag_wins():
    args = _libtpu_args(
        TPU_SPARSECORE_RESIDENT_CODE="1", LIBTPU_INIT_ARGS=f"{_FLAGS[0]}=true"
    )
    assert [a for a in args if a.startswith(_FLAGS[0])] == [f"{_FLAGS[0]}=true"]
    assert f"{_FLAGS[1]}=false" in args
