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
"""``dcp_online_lse_combine(..., w_uv=...)``: the pairs fast path projecting
the latent partial through W_UV inside the kernel.

The interpreter cases run DCP8 (8 virtual CPU devices) with the race detector
on and compare every output bit against ``fused_project_uv_vmem`` followed by
the V-space combine on the same inputs (empty-shard NaN partials, dead rows
past the live count). A W_UV with its head blocks rotated is the positive
control. The TPU v7x cases compile the kernel deviceless.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

_REPO_SRC = str(Path(__file__).resolve().parents[4] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from vllm_torchtpu.kernels.experimental.small_collectives import (  # noqa: E402
    dcp_lse_combine as comb,
)
from vllm_torchtpu.kernels.mla import project_uv  # noqa: E402

WORLD = 8
LOCAL = 8
LATENT = 512
VDIM = 256
CASES = ((96, 91), (48, 48), (32, 20))  # (tokens, live tokens)


def test_uv_supported_geometries():
    heads = WORLD * LOCAL
    for tokens, _ in CASES:
        assert comb.online_lse_combine_uv_supported(
            tokens, heads, WORLD, LATENT, VDIM, fast_pairs=True
        )
    # Chunked (two calls) at 128 tokens, and every other schedule: not fused.
    assert not comb.online_lse_combine_uv_supported(
        128, heads, WORLD, LATENT, VDIM, fast_pairs=True
    )
    assert not comb.online_lse_combine_uv_supported(
        96, heads, WORLD, LATENT, VDIM, fast_pairs=False
    )
    assert not comb.online_lse_combine_uv_supported(
        96, heads, WORLD, LATENT, VDIM, mode="flat", fast_pairs=True
    )


def _inputs(tokens: int, live: int, seed: int):
    rng = np.random.default_rng(seed)
    heads = WORLD * LOCAL
    part = rng.standard_normal((WORLD, tokens, heads, LATENT), dtype=np.float32)
    lse = (rng.standard_normal((WORLD, tokens, heads)) * 2.5).astype(np.float32)
    empty = rng.random((WORLD, tokens, heads)) < 0.25
    lse[empty] = -np.inf
    part[empty] = np.nan
    part = part.astype(jnp.bfloat16)
    if live < tokens:
        part[:, live:, :, :4] = np.array(np.nan, dtype=jnp.bfloat16)
        lse[:, live:, :] = 80.0
    w = (rng.standard_normal((heads, LATENT, VDIM)) / np.sqrt(LATENT)).astype(
        jnp.bfloat16
    )
    return part, lse, w


def _run_worker() -> dict:
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={WORLD}",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker8"],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-4000:] + proc.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def worker_results():
    return _run_worker()


def test_interpret_fused_projection_bitwise_and_race_free(worker_results):
    for key, case in sorted(worker_results["cases"].items()):
        assert case["bitwise"], (key, case)
        assert not case["races"], (key, case)
        assert case["nan"] == 0, (key, case)
    assert not worker_results["rotated_w"]["bitwise"]


@pytest.mark.parametrize("tokens", [48, 96])
def test_tpu7x_lowering(tokens, monkeypatch):
    from jax._src import tpu_custom_call
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    monkeypatch.setattr(tpu_custom_call, "ir_version_override", lambda: 16)
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="tpu7x:2x2x1",
        chip_config_name="megachip",
        num_slices=1,
    )
    mesh = Mesh(np.asarray(topo.devices[:WORLD]), ("dcp",))
    heads = WORLD * LOCAL
    spec = P("dcp")

    def body(p, ls, w, r, lv):
        return comb.dcp_online_lse_combine(
            p,
            ls,
            num_cores=WORLD,
            axis="dcp",
            mode="pairs",
            fast_pairs=True,
            rank=r,
            live_tokens=lv,
            w_uv=w,
        )

    def sharded(shape, dtype, s=spec):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, s))

    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec, spec, spec, spec, P()),
            out_specs=spec,
            check_vma=False,
        )
    )
    fn.lower(
        sharded((WORLD * tokens, heads, LATENT), jnp.bfloat16),
        sharded((WORLD * tokens, heads), jnp.float32),
        sharded((WORLD * heads, LATENT, VDIM), jnp.bfloat16),
        sharded((WORLD,), jnp.int32),
        sharded((1,), jnp.int32, P()),
    ).compile()


@pytest.mark.multichip
@pytest.mark.parametrize("tokens, live", CASES)
def test_multichip_tpu_fused_projection(tokens, live):
    """Compiled and run on the 8 TPU cores of one host, as the adapter calls it
    (pairs fast path, ``out_vmem`` on): the W_UV projection inside the combine
    against the float64 combine of the float64-projected partial."""
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devs = jax.devices()
    if len(devs) < WORLD or devs[0].platform != "tpu":
        pytest.skip(f"needs {WORLD} TPU cores")
    mesh = Mesh(np.asarray(devs[:WORLD]), ("dcp",))
    heads = WORLD * LOCAL
    spec = P("dcp")
    part, lse, w = _inputs(tokens, live, seed=200 + tokens)
    put = lambda x: jax.device_put(jnp.asarray(x), NamedSharding(mesh, spec))  # noqa: E731

    def body(p, ls, w_uv, r, lv):
        return comb.dcp_online_lse_combine(
            p,
            ls,
            num_cores=WORLD,
            axis="dcp",
            mode="pairs",
            fast_pairs=True,
            rank=r,
            live_tokens=lv,
            w_uv=w_uv,
        )

    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec, spec, spec, spec, P()),
            out_specs=spec,
            check_vma=False,
        )
    )
    got = np.asarray(
        fn(
            put(part.reshape(WORLD * tokens, heads, LATENT)),
            put(lse.reshape(WORLD * tokens, heads)),
            put(np.concatenate([w] * WORLD, axis=0)),
            put(np.arange(WORLD, dtype=np.int32)),
            jnp.asarray([live], dtype=jnp.int32),
        )
    ).astype(np.float32)
    got = got.reshape(WORLD, tokens, LOCAL, VDIM)
    p64 = np.asarray(part.astype(np.float32), dtype=np.float64)
    w64 = np.asarray(w.astype(np.float32), dtype=np.float64)
    projected = np.einsum("rthl,hlv->rthv", p64, w64).astype(np.float32)
    want = comb.reference_float64(projected, lse, live_tokens=live)
    g, r = got[:, :live], want[:, :live]
    assert not np.isnan(g).any()
    rel_l2 = np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-30)
    cos = float(np.sum(g * r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-30))
    assert rel_l2 < 8e-3 and cos > 0.99995, (rel_l2, cos)
    assert (got[:, live:] == 0).all()


def _worker_main():
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.asarray(jax.devices()[:WORLD]), ("dcp",))
    heads = WORLD * LOCAL
    spec = P("dcp")
    kw = dict(num_cores=WORLD, axis="dcp", mode="pairs", fast_pairs=True)

    def fused(p, ls, w, r, lv):
        return comb.dcp_online_lse_combine(p, ls, rank=r, live_tokens=lv, w_uv=w, **kw)

    def split(p, ls, w, r, lv):
        pv = project_uv.fused_project_uv_vmem(p, w, None, interpret=True)
        return comb.dcp_online_lse_combine(pv, ls, rank=r, live_tokens=lv, **kw)

    def run(f, part, lse, w, live):
        tokens = part.shape[1]
        put = lambda x: jax.device_put(jnp.asarray(x), NamedSharding(mesh, spec))  # noqa: E731
        args = (
            put(part.reshape(WORLD * tokens, heads, LATENT)),
            put(lse.reshape(WORLD * tokens, heads)),
            put(np.concatenate([w] * WORLD, axis=0)),
            put(np.arange(WORLD, dtype=np.int32)),
            jnp.asarray([live], dtype=jnp.int32),
        )
        fn = jax.jit(
            jax.shard_map(
                f,
                mesh=mesh,
                in_specs=(spec, spec, spec, spec, P()),
                out_specs=spec,
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        with (
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = np.asarray(jax.block_until_ready(fn(*args))).astype(np.float32)
        return out, bool(interpret_pallas_call.races.races_found)

    cases = {}
    for idx, (tokens, live) in enumerate(CASES):
        part, lse, w = _inputs(tokens, live, seed=idx)
        got, races = run(fused, part, lse, w, live)
        want, _ = run(split, part, lse, w, live)
        cases[f"t{tokens}_live{live}"] = {
            "bitwise": bool(np.array_equal(got, want, equal_nan=True)),
            "races": races,
            "nan": int(np.isnan(got).sum()),
        }
    part, lse, w = _inputs(96, 91, seed=0)
    got, _ = run(fused, part, lse, np.roll(w, LOCAL, axis=0), 91)
    want, _ = run(split, part, lse, w, 91)
    rotated = {"bitwise": bool(np.array_equal(got, want, equal_nan=True))}
    print("RESULT " + json.dumps({"cases": cases, "rotated_w": rotated}), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["worker8"]:
    _worker_main()
