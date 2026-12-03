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
"""`sp_norm.add_norm_quant` against model.py's unfused SP chain in jnp.

The cases run in a subprocess without XLA:CPU's excess precision, so bf16
rounds after every op in the interpreted kernel and the reference, as on the
TPU (XLA:CPU otherwise keeps f32 in between and skips the kernel's roundings).
"""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import sp_norm

EPS = 1e-6
CASES = [(256, 512, 128), (64, 384, 128), (480, 256, 128)]


def _reference(shard, update, weight):
    r = (shard.astype(jnp.float32) + update.astype(jnp.float32)).astype(jnp.bfloat16)
    x = r.astype(jnp.float32)
    var = jnp.mean(x * x, axis=-1, keepdims=True)
    normed = (x * jax.lax.rsqrt(var + EPS) * weight).astype(jnp.bfloat16)
    scale = jnp.abs(normed).max(-1, keepdims=True).astype(jnp.float32)
    scale = jnp.maximum(scale, 1e-12) / sp_norm.FP8_MAX
    q = (normed.astype(jnp.float32) / scale).astype(sp_norm.FP8)
    return r, q, scale


def _matches_reference(rows, hidden, block):
    rng = np.random.default_rng(rows + hidden)
    shard = jnp.asarray(rng.normal(0, 3, (rows, hidden)), jnp.bfloat16)
    update = jnp.asarray(rng.normal(0, 1, (rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1 + rng.normal(0, 0.3, (hidden,)), jnp.float32)
    got = sp_norm.add_norm_quant(
        shard, update, weight, eps=EPS, block_rows=block, interpret=True
    )
    want = _reference(shard, update, weight)
    np.testing.assert_array_equal(
        np.asarray(got[0], np.float32), np.asarray(want[0], np.float32)
    )
    np.testing.assert_allclose(np.asarray(got[2]), np.asarray(want[2]), rtol=1e-6)
    gq, wq = np.asarray(got[1], np.float32), np.asarray(want[1], np.float32)
    # x * (1 / s) may round one e4m3 step away from x / s on a rare element.
    assert np.mean(gq != wq) < 1e-3
    np.testing.assert_allclose(gq, wq, rtol=0.13)


def _bitexact_across_exponents():
    # Operands up to 2^30 apart and exact ties: the bf16 residual add and the
    # amax taken before the bf16 rounding must match the f32 chain bit for bit.
    rng = np.random.default_rng(7)
    rows, hidden = 64, 256
    e = rng.integers(-20, 20, (rows, hidden))
    m = lambda: 1 + rng.integers(0, 128, (rows, hidden)) / 128  # noqa: E731
    sign = lambda: rng.choice([-1.0, 1.0], (rows, hidden))  # noqa: E731
    shard = sign() * m() * 2.0**e
    update = sign() * m() * 2.0 ** (e - rng.integers(-30, 31, (rows, hidden)))
    shard[:8], update[:8] = 1.0, 2.0**-8
    shard, update = (jnp.asarray(a, jnp.bfloat16) for a in (shard, update))
    weight = jnp.asarray(1 + rng.normal(0, 0.3, (hidden,)), jnp.float32)
    got = sp_norm.add_norm_quant(shard, update, weight, eps=EPS, interpret=True)
    want = _reference(shard, update, weight)
    for g, w in zip(got[::2], want[::2]):
        np.testing.assert_array_equal(
            np.asarray(g, np.float32), np.asarray(w, np.float32)
        )


def _worker():
    checks = {str(c): (lambda c=c: _matches_reference(*c)) for c in CASES}
    checks["bitexact"] = _bitexact_across_exponents
    result = {}
    for name, check in checks.items():
        try:
            check()
            result[name] = ""
        except AssertionError as e:
            result[name] = str(e)[-2000:]
    print("RESULT " + json.dumps(result))


@pytest.fixture(scope="module")
def exact_rounding():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__], env=env, capture_output=True, text=True, timeout=540
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("case", CASES)
def test_matches_reference(exact_rounding, case):
    assert exact_rounding[str(case)] == ""


def test_residual_and_scale_bitexact_across_exponents(exact_rounding):
    assert exact_rounding["bitexact"] == ""


def test_step_rows():
    # Whole shards up to the block, else a divisor in whole 32-row e4m3 tiles.
    assert sp_norm.step_rows(48) == 48
    assert sp_norm.step_rows(1024) == 128
    assert sp_norm.step_rows(480) == 96
    assert sp_norm.step_rows(192) == 96
    assert sp_norm.step_rows(200) is None


if __name__ == "__main__":
    _worker()
