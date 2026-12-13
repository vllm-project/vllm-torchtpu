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
control. The relayed Stage 1 (``UvSchedule.relay_diag``) is checked against a
float64 oracle for every diagonal XOR. The TPU v7x cases compile the kernel
deviceless.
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
    assert not comb.online_lse_combine_uv_supported(
        96, heads, WORLD, LATENT, VDIM, wire="int8", fast_pairs=True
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


def _oracle_f64(part, lse, w, live):
    """float64 LSE combine of the projected partials, per core ``[T, local, V]``."""
    p = np.nan_to_num(part.astype(np.float64))
    pv = np.einsum("nthc,hcv->nthv", p, w.astype(np.float64))
    lf = lse.astype(np.float64)
    lf[:, live:] = -np.inf
    fin = np.isfinite(lf)
    mx = np.max(np.where(fin, lf, -np.inf), axis=0)
    ex = np.where(fin, np.exp(lf - np.where(np.isfinite(mx), mx, 0.0)), 0.0)
    den = ex.sum(axis=0)
    wgt = np.where(den > 0, ex / np.where(den > 0, den, 1.0), 0.0)
    out = (wgt[..., None] * pv).sum(axis=0)
    return out.reshape(out.shape[0], WORLD, LOCAL, VDIM).transpose(1, 0, 2, 3)


def test_relay_geometry():
    heads = WORLD * LOCAL
    for tokens in (32, 48, 64, 80, 96):
        assert comb.relay_geometry_supported(tokens, heads, WORLD)
        assert comb.online_lse_combine_uv_supported(
            tokens, heads, WORLD, LATENT, VDIM, fast_pairs=True,
            uv_schedule=comb.UvSchedule(relay_diag=3),
        )
    assert not comb.relay_geometry_supported(16, heads, WORLD)  # one row chunk
    assert not comb.relay_geometry_supported(96, 2 * heads, 2 * WORLD)  # 8 chips


def test_lse_headers_layout():
    """Header row r, lane c of destination d holds lse[(r * 128 + c) // local,
    d * local + c % local]; rows past the tokens hold -inf."""
    from jax.experimental import pallas as pl

    for tokens, local, cores in ((96, 8, 8), (40, 8, 8), (96, 4, 16), (256, 8, 8)):
        heads = local * cores
        chunks = -(-tokens * local // 128)
        blocks = -(-chunks // 8)
        shape = (cores, 16, blocks * 128)
        lse = np.random.default_rng(tokens).standard_normal((tokens, heads))
        lse = lse.astype(np.float32)
        lse[1, 2] = -np.inf
        flat = np.full((cores, blocks * 8 * 128), -np.inf, np.float32)
        for d in range(cores):
            vals = lse[:, d * local : (d + 1) * local].reshape(-1)
            flat[d, : vals.size] = vals
        want_f32 = np.stack(
            [
                np.concatenate(
                    [
                        f.reshape(blocks * 8, 128)[b * 8 : (b + 1) * 8]
                        for b in range(blocks)
                    ],
                    axis=1,
                )
                for f in flat
            ]
        )

        def pack(l_ref, o_ref, tokens=tokens, local=local, cores=cores, blocks=blocks):
            for d, h in enumerate(
                comb._pack_all_lse_headers(l_ref[...], tokens, cores, local, blocks)
            ):
                o_ref[d] = h

        def as_int16(x_ref, o_ref, cores=cores):
            for d in range(cores):
                o_ref[d] = pltpu.bitcast(x_ref[d], jnp.int16)

        out = jax.ShapeDtypeStruct(shape, jnp.int16)
        got = pl.pallas_call(pack, out_shape=out, interpret=True)(jnp.asarray(lse))
        want = pl.pallas_call(as_int16, out_shape=out, interpret=True)(
            jnp.asarray(want_f32)
        )
        assert np.array_equal(np.asarray(got), np.asarray(want)), (tokens, local, cores)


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
        assert case["bitwise_old_order"], (key, case)
        assert not case["races"], (key, case)
        assert case["nan"] == 0, (key, case)
    assert not worker_results["rotated_w"]["bitwise"]


def test_interpret_relay_matches_the_oracle_and_race_free(worker_results):
    """Each relayed half takes one extra bf16 rounding: its error to the float64
    oracle stays within 1.25x of the direct exchange's; dead rows are 0; a
    rotated W_UV (a head block projected with another head's weights) or a
    dropped relay half fails the same bound."""
    for key, case in sorted(worker_results["relay"].items()):
        assert not case["races"] and case["nan"] == 0, (key, case)
        assert case["dead_nonzero"] == 0, (key, case)
        assert case["rel_l2"] < 1.25 * case["direct_rel_l2"], (key, case)
    rot = worker_results["relay_rotated_w"]
    assert rot["rel_l2"] > 10 * rot["direct_rel_l2"], rot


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

    def scheduled(sched):
        def f(p, ls, w, r, lv):
            return comb.dcp_online_lse_combine(
                p, ls, rank=r, live_tokens=lv, w_uv=w, uv_schedule=sched, **kw
            )

        return f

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

    def rel_l2(out, ref):
        o = out.reshape(ref.shape).astype(np.float64)
        return float(np.linalg.norm(o - ref) / np.linalg.norm(ref))

    cases, relay = {}, {}
    old_order = scheduled(comb.UvSchedule(mate_lead=2))
    for idx, (tokens, live) in enumerate(CASES + ((96, 40),)):
        part, lse, w = _inputs(tokens, live, seed=idx)
        got, races = run(fused, part, lse, w, live)
        want, _ = run(split, part, lse, w, live)
        old, _ = run(old_order, part, lse, w, live)
        cases[f"t{tokens}_live{live}"] = {
            "bitwise": bool(np.array_equal(got, want, equal_nan=True)),
            "bitwise_old_order": bool(np.array_equal(got, old, equal_nan=True)),
            "races": races,
            "nan": int(np.isnan(got).sum()),
        }
        ref = _oracle_f64(part, lse, w, live)
        for diag in (1, 2, 3):
            rl, rl_races = run(scheduled(comb.UvSchedule(relay_diag=diag)), part, lse, w, live)
            rl4 = rl.reshape(ref.shape)
            relay[f"t{tokens}_live{live}_d{diag}"] = {
                "races": rl_races,
                "nan": int(np.isnan(rl).sum()),
                "dead_nonzero": int((rl4[:, live:] != 0).sum()),
                "rel_l2": rel_l2(rl, ref),
                "direct_rel_l2": rel_l2(got, ref),
            }
    part, lse, w = _inputs(96, 91, seed=0)
    got, _ = run(fused, part, lse, np.roll(w, LOCAL, axis=0), 91)
    want, _ = run(split, part, lse, w, 91)
    rotated = {"bitwise": bool(np.array_equal(got, want, equal_nan=True))}
    ref = _oracle_f64(part, lse, w, 91)
    rl, _ = run(scheduled(comb.UvSchedule(relay_diag=3)), part, lse, np.roll(w, LOCAL, axis=0), 91)
    relay_rot = {"rel_l2": rel_l2(rl, ref), "direct_rel_l2": rel_l2(want, ref)}
    print(
        "RESULT "
        + json.dumps(
            {"cases": cases, "rotated_w": rotated, "relay": relay, "relay_rotated_w": relay_rot}
        ),
        flush=True,
    )


if __name__ == "__main__" and sys.argv[1:] == ["worker8"]:
    _worker_main()
