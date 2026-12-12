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
"""TPU_DCP_LSE_SMALL_AG: the reduce-scatter merge's lse all-gather as the Pallas
small all-gather, bit for bit the XLA all-gather it replaces.

Checked:

* the per-rank body (`lse_small_ag_local`) against `lax.all_gather` on 8 CPU
  devices in Pallas interpret mode, on a (1, 8) and a (2 lanes, 4) mesh, with
  rank and lane handed in as data as the bridge hands them, at the 32 / 48 /
  64-token buckets, on lse blocks with -inf rows, +-0 and denormals; and two
  calls back to back in one program (the kernel's shared collective id);
* positive controls the comparison must catch: a wrong rank, a wrong lane, a
  transposed reshape of the gathered block, a one-ulp change;
* `cp_lse_ag_out_rs` with the pre-gathered lse against its own all-gather,
  bit for bit, and its shape check;
* the flag's registration (off by default, in the compile key) and the
  wiring: which steps take it (backbone, the measured buckets, the flags
  it needs) and that the merge then hands the gathered lse on.
"""

import os
import signal
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed import dcp as dcp_mod
from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.layers.adapter import cp_mla_attention as cpm

_CPU8_WORKER_ENV = "_DCP_LSE_SMALL_AG_CPU8_WORKER"
_CPU8_TIMEOUT_S = 540
_N = 8
_H = 64
_FLAGS = {
    "TPU_DCP_LSE_SMALL_AG": "1",
    "TPU_DCP_RANK_OPERAND": "1",
    "TPU_DCP_INDEXER_SMALL_AG": "1",
    "TPU_SC_TOPK_DCP_MERGE_FLAT": "1",
}


def _lse_blocks(n, tokens, seed, heads=_H):
    """Per-rank f32 lse [tokens, H] with -inf rows (no owned top-k), +-0 and
    denormals: only bits move, so any pattern must come back as is."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, tokens, heads)).astype(np.float32) * 8
    x[:, ::5, :] = -np.inf
    x[:, 1, :4] = np.array([0.0, -0.0, 1e-40, -1e-40], np.float32)
    return x


# --- wiring and the torch-level merge (no devices) ------------------------


def test_flag_registered_off_by_default_and_in_the_compile_key():
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TPU_DCP_LSE_SMALL_AG", None)
        assert envs.TPU_DCP_LSE_SMALL_AG is False
    with mock.patch.dict(os.environ, {"TPU_DCP_LSE_SMALL_AG": "1"}):
        assert envs.TPU_DCP_LSE_SMALL_AG is True
    # Arms that differ only in this flag must not share compiled artifacts.
    assert "TPU_DCP_LSE_SMALL_AG" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize("tokens", [16, 32, 48, 64, 80, 96])
def test_applies_up_to_its_bound(tokens):
    with mock.patch.dict(os.environ, _FLAGS):
        assert cpm.lse_small_ag_applies(tokens, _N) == (tokens <= 64)


@pytest.mark.parametrize("off", list(_FLAGS))
def test_needs_every_flag(off):
    with mock.patch.dict(os.environ, {**_FLAGS, off: "0"}):
        assert not cpm.lse_small_ag_applies(64, _N)


def test_needs_a_group():
    with mock.patch.dict(os.environ, _FLAGS):
        assert not cpm.lse_small_ag_applies(64, 1)


class _FakeGroup:
    """One rank's view of a DCP group whose peers' lse are known."""

    def __init__(self, lses_all, rank):
        self.lses_all = lses_all
        self.world_size = lses_all.shape[0]
        self.rank_in_group = rank
        self.gathers = 0

    def all_gather(self, x, dim=0):
        assert dim == 0
        self.gathers += 1
        return torch.as_tensor(self.lses_all)

    def reduce_scatter(self, x, dim=1):
        # Deterministic stand-in: this rank's head slice of its own operand.
        heads = x.shape[dim] // self.world_size
        start = self.rank_in_group * heads
        return x.narrow(dim, start, heads).contiguous()


@pytest.mark.parametrize("tokens", [32, 48, 64])
def test_pre_gathered_lse_is_the_all_gather_bit_for_bit(tokens):
    lses_all = _lse_blocks(_N, tokens, seed=tokens)
    rank = 3
    rng = np.random.default_rng(1)
    output = torch.as_tensor(
        rng.standard_normal((tokens, _H, 512)), dtype=torch.bfloat16
    )
    lse = torch.as_tensor(lses_all[rank])
    g_ref = _FakeGroup(lses_all, rank)
    ref, ref_lse = dcp_comm.cp_lse_ag_out_rs(output, lse, g_ref, return_lse=True)
    g_new = _FakeGroup(lses_all, rank)
    got, got_lse = dcp_comm.cp_lse_ag_out_rs(
        output, lse, g_new, return_lse=True, lses=torch.as_tensor(lses_all)
    )
    assert (g_ref.gathers, g_new.gathers) == (1, 0)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(got_lse.view(torch.int32), ref_lse.view(torch.int32))


@pytest.mark.parametrize(
    "shape", [(_N * 64, _H), (64, _N, _H), (_N, 64, _H // 2), (_N - 1, 64, _H)]
)
def test_pre_gathered_lse_shape_is_checked(shape):
    lses_all = _lse_blocks(_N, 64, seed=2)
    group = _FakeGroup(lses_all, 0)
    output = torch.zeros((64, _H, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="lses must be"):
        dcp_comm.cp_lse_ag_out_rs(
            output, torch.as_tensor(lses_all[0]), group, lses=torch.zeros(shape)
        )


@pytest.mark.parametrize(
    "tokens, backbone, taken",
    [(48, True, True), (64, True, True), (48, False, False), (80, True, False)],
)
def test_merge_hands_the_gathered_lse_on(tokens, backbone, taken):
    lses_all = _lse_blocks(_N, tokens, seed=7)
    group = _FakeGroup(lses_all, 2)
    output = torch.zeros((tokens, _H, 512), dtype=torch.bfloat16)
    lse = torch.as_tensor(lses_all[2])
    seen = {}

    def fake_rs(o, lse_, g, rs_dtype=None, lses=None):
        seen["lses"] = lses
        return o[:, : _H // _N]

    small = mock.Mock(side_effect=lambda lse_, w: torch.as_tensor(lses_all))
    env = {
        **_FLAGS,
        "TPU_DCP_LSE_MERGE_A2A": "0",
        "TPU_DCP_MERGE_CHUNKED": "0",
        "TPU_MTP_DCP_MERGE_SIZED": "0",
    }
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.object(cpm, "get_dcp_group", return_value=group),
        mock.patch.object(cpm, "lse_small_ag", small),
        mock.patch.object(cpm, "cp_lse_ag_out_rs", fake_rs),
    ):
        cpm.merge_lse_partials_scatter_heads(output, lse, is_backbone=backbone)
    assert small.called == taken
    assert (seen["lses"] is not None) == taken


def test_an_unbuilt_op_raises():
    """With the flag on and the step eligible, a merge whose op was never
    built raises: it neither builds the op inside the trace nor falls back."""
    group = _FakeGroup(_lse_blocks(_N, 64, seed=3), 0)
    env = {
        **_FLAGS,
        "TPU_DCP_LSE_MERGE_A2A": "0",
        "TPU_DCP_MERGE_CHUNKED": "0",
        "TPU_MTP_DCP_MERGE_SIZED": "0",
    }
    output = torch.zeros((64, _H, 512), dtype=torch.bfloat16)
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.object(cpm, "get_dcp_group", return_value=group),
        mock.patch.dict(cpm._LSE_SMALL_AG_OPS, clear=True),
        pytest.raises(RuntimeError, match="never built"),
    ):
        cpm.merge_lse_partials_scatter_heads(output, torch.zeros((64, _H)))
    assert group.gathers == 0


def test_fake_has_the_gathered_shape():
    with mock.patch.object(
        cpm, "get_dcp_group", return_value=SimpleNamespace(world_size=_N)
    ):
        out = cpm._lse_small_ag_fake(
            torch.zeros(48 * _H), torch.zeros(1), torch.zeros(1)
        )
    assert tuple(out.shape) == (_N * 48 * _H,)


@pytest.mark.parametrize("off", [k for k in _FLAGS if k != "TPU_DCP_LSE_SMALL_AG"])
def test_prebuild_refuses_a_missing_prerequisite(off):
    """With a needed flag off, the model-build hook raises and builds nothing:
    a rank operand built anyway would make the warmup's traces lift different
    buffers (`_retain_rank`) while the gate stays false."""
    built = mock.Mock(return_value="op")
    with (
        mock.patch.dict(os.environ, {**_FLAGS, off: "0"}),
        mock.patch.object(cpm, "_build_lse_small_ag", built),
        mock.patch.object(cpm, "_DCP_RANK", None),
        mock.patch.dict(cpm._LSE_SMALL_AG_OPS, clear=True),
        mock.patch.object(dcp_mod, "dcp_rank_operand", lambda d=None: torch.zeros(1)),
        mock.patch.object(dcp_mod, "dcp_lane_operand", lambda d=None: torch.zeros(1)),
    ):
        with pytest.raises(ValueError, match=off):
            cpm.prebuild_lse_small_ag(_N)
        assert cpm._DCP_RANK is None
        assert _N not in cpm._LSE_SMALL_AG_OPS
    assert not built.called


def test_prebuild_and_gate_check_the_same_flags():
    # One list for both: the gate (test_needs_every_flag) and the model-build
    # hook (test_prebuild_refuses_a_missing_prerequisite).
    assert set(cpm.LSE_SMALL_AG_NEEDS) == set(_FLAGS) - {"TPU_DCP_LSE_SMALL_AG"}


@pytest.mark.parametrize("tokens", [48, 64])
def test_wrapper_returns_the_gathered_blocks_rank_major(tokens):
    """`lse_small_ag` casts this rank's lse to f32, flattens it, calls the op
    with the rank and lane operands, and reshapes its rank-major output to
    [world, T, H]: with distinct, non-zero blocks per rank, a bf16 input and
    distinct operand objects, a dropped cast, swapped operands or a wrong
    flatten / reshape order cannot pass."""
    rank = 5
    lse_in = torch.as_tensor(_lse_blocks(1, tokens, seed=5)[0]).to(torch.bfloat16)
    lses_all = _lse_blocks(_N, tokens, seed=6)
    lses_all[:, 0, :] = np.arange(1, _N + 1, dtype=np.float32)[:, None]
    lses_all[rank] = lse_in.float().numpy()
    rank_operand = torch.full((1,), rank, dtype=torch.int32)
    lane_operand = torch.full((1,), 1, dtype=torch.int32)

    def op(flat, rank_op, lane_op):  # an all-gather whose peers are known
        assert flat.dtype == torch.float32
        assert torch.equal(flat, lse_in.float().reshape(-1))
        assert rank_op is rank_operand and lane_op is lane_operand
        return torch.as_tensor(lses_all.reshape(-1))

    with (
        mock.patch.dict(cpm._LSE_SMALL_AG_OPS, {_N: op}),
        mock.patch.object(cpm, "_DCP_RANK", rank_operand),
        mock.patch.object(
            dcp_mod, "dcp_lane_operand", lambda device=None: lane_operand
        ),
    ):
        got = cpm.lse_small_ag(lse_in, _N)
    assert tuple(got.shape) == (_N, tokens, _H)
    assert torch.equal(
        got.view(torch.int32), torch.as_tensor(lses_all).view(torch.int32)
    )


# --- the per-rank body on 8 CPU devices (Pallas interpret) ----------------


@pytest.fixture(scope="module")
def _cpu8_worker_run(request: pytest.FixtureRequest) -> bool:
    """Run the 8-CPU-device Pallas interpret tests in an isolated subprocess."""
    import re
    import subprocess
    import sys

    if os.environ.get(_CPU8_WORKER_ENV) == "1":
        return True
    targets = [
        f"{__file__}::{item.nodeid.split('::', 1)[1]}"
        for item in request.session.items
        if item.path == request.path
        and "_cpu8_worker_run" in getattr(item, "fixturenames", ())
    ]
    assert targets
    flags = re.sub(
        r"--xla_force_host_platform_device_count=\S+",
        "",
        os.environ.get("XLA_FLAGS", ""),
    ).strip()
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={_N}".strip(),
    )
    env[_CPU8_WORKER_ENV] = "1"
    # Below the CPU lane's 600 s per-test timeout, so this one fires first; the
    # child runs in its own process group, which is killed on any exit.
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-q",
            "--tb=short",
            *targets,
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=_CPU8_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        output = f"timed out after {_CPU8_TIMEOUT_S} s\n{exc.output or ''}"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=60)
    if proc.returncode != 0:
        pytest.fail(
            f"8-CPU-device subprocess failed (exit {proc.returncode}):\n"
            f"{output[-8000:]}"
        )
    return False


def _gather_both(
    lanes, tokens, *, rank_shift=0, lane_shift=0, twice=False, seed=0, heads=_H
):
    """(small all-gather body, lax.all_gather) of per-core lse blocks on a
    (lanes, 8 / lanes) mesh; returns ([cores, world * T * H] each, blocks)."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    world = _N // lanes
    devs = sorted(jax.devices("cpu"), key=lambda d: d.id)[:_N]
    mesh = Mesh(np.asarray(devs).reshape(lanes, world), ("lane", "dcp"))
    lane_axis = "lane" if lanes > 1 else None
    blocks = _lse_blocks(_N, tokens, seed=seed + tokens, heads=heads)
    spec = P(("lane", "dcp"))
    sh = NamedSharding(mesh, spec)
    x = jax.device_put(jnp.asarray(blocks.reshape(-1)), sh)
    ranks = (np.tile(np.arange(world), lanes) + rank_shift) % world
    lane_ids = (np.repeat(np.arange(lanes), world) + lane_shift) % lanes
    r = jax.device_put(jnp.asarray(ranks, jnp.int32), sh)
    ln = jax.device_put(jnp.asarray(lane_ids, jnp.int32), sh)

    def small(xx, rr, ll):
        out = cpm.lse_small_ag_local(
            xx, rr, ll, world=world, axis_name="dcp", lane_axis=lane_axis
        )
        if twice:  # a second call in the same program reuses the collective id
            out = jnp.concatenate(
                [
                    out,
                    cpm.lse_small_ag_local(
                        xx + 1,
                        rr,
                        ll,
                        world=world,
                        axis_name="dcp",
                        lane_axis=lane_axis,
                    ),
                ]
            )
        return out

    def xla(xx, rr, ll):
        out = lax.all_gather(xx, "dcp", tiled=True)
        if twice:
            out = jnp.concatenate([out, lax.all_gather(xx + 1, "dcp", tiled=True)])
        return out

    def run(body):
        f = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec, check_vma=False
            )
        )
        return np.asarray(f(x, r, ln)).reshape(_N, -1)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        got = run(small)
    want = run(xla)
    return got, want, blocks


@pytest.mark.parametrize("lanes", [1, 2])
@pytest.mark.parametrize("tokens", [32, 48, 64])
def test_cpu8_body_is_the_all_gather_bit_for_bit(_cpu8_worker_run, lanes, tokens):
    if not _cpu8_worker_run:
        return
    got, want, _ = _gather_both(lanes, tokens)
    np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))


@pytest.mark.parametrize("lanes", [1, 2])
@pytest.mark.parametrize(
    "tokens, heads",
    # 256 / 512 / 2560 / 1536 words: not a multiple of the kernel's 1024-word
    # tile (the all-to-all cap lowered, an extra 40-token bucket, 32 heads).
    [(4, 64), (8, 64), (40, 64), (48, 32)],
)
def test_cpu8_unaligned_block_is_the_all_gather_bit_for_bit(
    _cpu8_worker_run, lanes, tokens, heads
):
    if not _cpu8_worker_run:
        return
    got, want, _ = _gather_both(lanes, tokens, heads=heads)
    np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))


def test_cpu8_two_calls_in_one_program(_cpu8_worker_run):
    if not _cpu8_worker_run:
        return
    got, want, _ = _gather_both(2, 64, twice=True)
    np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))


@pytest.mark.parametrize("fault", ["rank", "lane", "transpose", "ulp"])
def test_cpu8_faults_are_caught(_cpu8_worker_run, fault):
    if not _cpu8_worker_run:
        return
    lanes, tokens = 2, 48
    world = _N // lanes
    got, want, blocks = _gather_both(
        lanes,
        tokens,
        rank_shift=int(fault == "rank"),
        lane_shift=int(fault == "lane"),
        seed=11,
    )
    if fault == "transpose":  # gathered [world * T * H] read as [T, world, H]
        got = got.reshape(_N, tokens, world, _H).transpose(0, 2, 1, 3).reshape(_N, -1)
    if fault == "ulp":
        got = got.copy()
        got.view(np.int32)[0, 7] ^= 1
    assert not np.array_equal(got.view(np.int32), want.view(np.int32)), fault


@pytest.mark.parametrize("tokens", [48, 64])
def test_cpu8_lowers_for_tpu(_cpu8_worker_run, tokens):
    """The bridged body lowers for the TPU platform on CPU (abstract TPU7x)."""
    if not _cpu8_worker_run:
        return
    import jax
    import jax.numpy as jnp
    from jax._src.mesh import AbstractDevice, AbstractMesh
    from jax.sharding import PartitionSpec as P

    # The shard_map's own mesh, abstract, carrying the TPU generation Mosaic asks for.
    amesh = AbstractMesh(
        (2, 4),
        ("lane", "dcp"),
        abstract_device=AbstractDevice(
            device_kind="TPU7x", num_cores=1, platform="tpu"
        ),
    )
    spec = P(("lane", "dcp"))

    def body(xx, rr, ll):
        return cpm.lse_small_ag_local(
            xx, rr, ll, world=4, axis_name="dcp", lane_axis="lane"
        )

    f = jax.jit(
        jax.shard_map(
            body, mesh=amesh, in_specs=(spec,) * 3, out_specs=spec, check_vma=False
        )
    )
    sh = jax.sharding.NamedSharding(amesh, spec)
    args = (
        jax.ShapeDtypeStruct((_N * tokens * _H,), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((_N,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((_N,), jnp.int32, sharding=sh),
    )
    with jax.sharding.use_abstract_mesh(amesh):
        text = f.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text


# --- the served compile: one trace with the token dim symbolic ------------

# A DCP8 decode configuration (--max-num-batched-tokens 4096): its token
# buckets and every flag the DCP merge routing traced below reads, with
# TPU_DCP_LSE_SMALL_AG on.
_CONFIG_BUDGET = 4096
_CONFIG_ENV = {
    "TPU_TOKEN_BUCKET_EXTRA": "4,8,48,80,96",
    "TPU_DCP_LSE_SMALL_AG": "1",
    "TPU_DCP_INDEXER_SMALL_AG": "1",
    "TPU_DCP_LSE_MERGE_A2A": "1",
    "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS": "32",
    "TPU_DCP_LSE_MERGE_A2A_PACK": "1",
    "TPU_DCP_LSE_MERGE_A2A_REAL_ROWS": "1",
    "TPU_DCP_MERGE_CHUNKED": "8",
    "TPU_DCP_MERGE_CHUNKED_LSE_AG": "1",
    "TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS": "2048",
    "TPU_DCP_MERGE_CHUNKED_MIN_TOKENS": "512",
    "TPU_DCP_MERGE_CHUNKED_SMALL": "2",
    "TPU_DCP_MERGE_RS_BF16": "1",
    "TPU_DCP_MERGE_VSPACE_FUSED": "1",
    "TPU_DCP_MERGE_WEIGHTED_HM": "1",
    "TPU_DCP_MERGE_WEIGHTED_HM_MIN_TOKENS": "2048",
    "TPU_DCP_MLA_FUSED_PREP": "1",
    "TPU_DCP_MLA_MASK_IN_KERNEL": "1",
    "TPU_DCP_MLA_MERGE_PIECES": "2",
    "TPU_DCP_MLA_SEND_LAYOUT": "1",
    "TPU_DCP_MLA_SEND_LAYOUT_MIN_TOKENS": "0",
    "TPU_DCP_MLA_SEND_SMALL_A2A": "1",
    "TPU_DCP_MLA_SEND_SMALL_A2A_MAX_TOKENS": "32",
    "TPU_DCP_MLA_SMALL_CHUNK_BATCH": "4",
    "TPU_DCP_MLA_SMALL_CHUNK_TOKENS": "32",
    "TPU_DCP_MLA_TOPK_CAP": "512",
    "TPU_DCP_MLA_UV_BEFORE_MERGE": "1",
    "TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS": "512",
    "TPU_DCP_RANK_OPERAND": "1",
    "TPU_DCP_RS_OUT_PRECISION": "1",
    "TPU_MLA_DECODE_BODY_LEVERS": "1",
    "TPU_MLA_DECODE_ROW_WIDTHS": "128,256,384",
    "TPU_MLA_FUSED_SMALL_A2A": "1",
    "TPU_MLA_FUSED_SMALL_A2A_BUCKETS": "4=kv@16",
    "TPU_MLA_FUSED_SMALL_A2A_MERGE": "1",
    "TPU_MLA_FUSED_SMALL_A2A_MERGE_MAX_TOKENS": "4",
    "TPU_MLA_SPARSE_SPLIT_Q": "1",
    "TPU_MTP_DCP_MERGE_SIZED": "1",
    "TPU_MTP_DCP_MERGE_SMALL_A2A_MAX_TOKENS": "8",
    "TPU_SC_TOPK_DCP_MERGE_FLAT": "1",
    "TPU_SMALL_COLL_HBM_OPERAND": "1",
}
# Read by the same gates and left at their defaults.
_CONFIG_UNSET = ("TPU_MLA_FUSED_SMALL_A2A_VMEM_MIB", "TPU_MLA_FUSED_XCHG_MAX_TOKENS")
# The 4-chip DCP8 decode kernel's q heads and latent width.
_VDIM = 512
_STANDIN = []


def _lse_small_ag_standin():
    """A CPU custom op in place of the registered Pallas op. Dynamo sees it
    through the real fake (`_lse_small_ag_fake`); its eager body only repeats
    the block, which has the gathered shape, not the gathered values."""
    if not _STANDIN:

        @torch.library.custom_op("lse_small_ag_test::standin", mutates_args=())
        def standin(
            lse_flat: torch.Tensor, rank: torch.Tensor, lane: torch.Tensor
        ) -> torch.Tensor:
            return lse_flat.repeat(_N)

        standin.register_fake(cpm._lse_small_ag_fake)
        _STANDIN.append(standin)
    return _STANDIN[0]


def _config_sizes(monkeypatch):
    """The configuration's compile sizes, derived as the platform derives them."""
    from vllm_torchtpu.platforms.tpu_platform import _get_token_paddings

    monkeypatch.setenv("TPU_TOKEN_BUCKET_EXTRA", _CONFIG_ENV["TPU_TOKEN_BUCKET_EXTRA"])
    extra = list(cpm.envs.TPU_TOKEN_BUCKET_EXTRA)
    return _get_token_paddings(16, _CONFIG_BUDGET, extra)


def _merge_trace(monkeypatch, sizes, backend="eager", options=None, gate=None):
    """Compile the backbone's DCP merge routing the way vLLM compiles the
    forward around it (the token dim marked dynamic; fullgraph=True,
    dynamic=False, so specializing that dim raises) under the configuration's
    flags, and call it at each size. The routing is attention.py's, in its
    order: W_UV before the merge, the kernel-written send buffer (and the fused
    exchange inside it), the V-space chunked merge, then
    merge_lse_partials_scatter_heads with its own gates and the small
    all-gather's. Every gate is the real function. The small all-gather's path
    is real down to the registered op: lse_small_ag (flatten, op, reshape), the
    op's fake, and cp_lse_ag_out_rs with its `lses` check (CPU branch). The
    all-to-all and chunked merges are stand-ins; each call records the path it
    took."""
    from vllm_torchtpu.layers.adapter import attention

    for name, value in _CONFIG_ENV.items():
        monkeypatch.setenv(name, value)
    for name in _CONFIG_UNSET:
        monkeypatch.delenv(name, raising=False)
    if gate is not None:
        monkeypatch.setattr(cpm, "lse_small_ag_applies", gate)
    paths = []
    group = SimpleNamespace(
        world_size=_N,
        rank_in_group=0,
        all_gather=lambda x, dim=0: torch.cat([x] * _N, dim=dim),
        reduce_scatter=lambda x, dim=1: x.narrow(dim, 0, x.shape[dim] // _N),
    )
    heads = _H // _N

    def a2a(o, lse_, g, **kw):
        paths.append("a2a")
        return o[:, :heads] * 1

    def chunked(o, lse_, g, chunks, rs_dtype=None, vspace=None):
        paths.append("chunked")
        return o[:, :heads] * 2

    def rs(o, lse_, g, rs_dtype=None, lses=None):
        paths.append("rs" if lses is None else "rs+small_ag")
        return dcp_comm.cp_lse_ag_out_rs(o, lse_, g, rs_dtype=rs_dtype, lses=lses)

    monkeypatch.setattr(cpm, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cpm, "merge_lse_partials_all_to_all", a2a)
    monkeypatch.setattr(cpm, "_merge_chunked", chunked)
    monkeypatch.setattr(cpm, "cp_lse_ag_out_rs", rs)
    # The real lse_small_ag runs: the registered op is a CPU stand-in with the
    # real fake, and the rank and lane operands are built before the trace, as
    # prebuild_lse_small_ag builds them at model build.
    monkeypatch.setitem(cpm._LSE_SMALL_AG_OPS, _N, _lse_small_ag_standin())
    monkeypatch.setattr(cpm, "_DCP_RANK", torch.zeros(1, dtype=torch.int32))
    lane = torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(dcp_mod, "dcp_lane_operand", lambda device=None: lane)
    monkeypatch.setattr(cpm, "_retain_rank", lambda t: t)

    def forward(output, lse):
        torch._check(output.shape[0] == lse.shape[0])
        tokens = output.shape[0]
        uv_first = attention._uv_before_merge_applies(tokens, True)
        if not uv_first and cpm.send_layout_applies(
            tokens, _H, _VDIM, torch.bfloat16, True
        ):
            if cpm.fused_small_a2a_applies(tokens):
                paths.append("fused")
                return output[:, :heads] * 5
            paths.append("send")
            return output[:, :heads] * 6
        if uv_first and cpm.vspace_fused_applies(tokens, True):
            return cpm.merge_lse_partials_scatter_heads_vspace(
                output, lse, output, None
            )
        return cpm.merge_lse_partials_scatter_heads(
            output, lse, is_backbone=True, wire_dtype=output.dtype
        )

    torch._dynamo.reset()
    compiled = torch.compile(
        forward, backend=backend, fullgraph=True, dynamic=False, options=options
    )
    ran = []
    for tokens in sizes:
        output = torch.zeros((tokens, _H, 8), dtype=torch.bfloat16)
        lse = torch.zeros((tokens, _H))
        torch._dynamo.mark_dynamic(output, 0)
        torch._dynamo.mark_dynamic(lse, 0)
        paths.clear()
        compiled(output, lse)
        ran.append(list(paths))
    torch._dynamo.reset()
    return ran


def _expected_path(tokens):
    if tokens <= 32:
        return None  # one of the decode exchanges, never the small all-gather's
    if tokens <= 64:
        return ["rs+small_ag"]
    if tokens <= 256:
        return ["rs"]
    return ["chunked"]


def test_merge_traces_with_a_dynamic_token_dim_at_every_compile_size(monkeypatch):
    """Every compile size of the configuration traces the merge routing with the token
    dim symbolic (a specialized marked-dynamic dim raises
    ConstraintViolationError) and takes its path: a decode exchange up to 32
    tokens, the reduce-scatter with the Pallas lse gather at 48 and 64, the
    plain reduce-scatter to 256, the chunked V-space merge above."""
    sizes = _config_sizes(monkeypatch)
    assert sizes == [4, 8, 16, 32, 48, 64, 80, 96, 128, 256, 512, 1024, 2048, 4096]
    for tokens, path in zip(sizes, _merge_trace(monkeypatch, sizes)):
        expected = _expected_path(tokens)
        if expected is None:
            assert path in (["fused"], ["send"], ["a2a"]), (tokens, path)
        else:
            assert path == expected, (tokens, path)


def test_dynamic_trace_catches_a_specializing_gate(monkeypatch):
    """Positive control: an equality gate on the token count pins the symbolic
    dim to one value and fails the same trace."""
    with pytest.raises(
        Exception, match="ConstraintViolation|specializ|marked as dynamic"
    ):
        _merge_trace(monkeypatch, [48], gate=lambda tokens, world: tokens == 48)


def _guard_free_shape_env(monkeypatch, tokens):
    """Trace once at `tokens` with every guard dropped, as vLLM's wrapper does
    (guard_filter_fn=skip_all_guards_unsafe), and return the trace's ShapeEnv,
    which shape_variants reads to decide the buckets this trace may build."""
    from vllm_torchtpu.compilation import shape_variants

    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    ran = _merge_trace(
        monkeypatch,
        [tokens],
        backend=capture,
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    return ran[0], shape_variants.trace_shape_env(graphs[0])


@pytest.mark.parametrize("tokens", [4, 16, 32, 48, 64, 80, 256, 512, 4096])
def test_guard_free_traces_keep_the_small_ag_buckets_apart(monkeypatch, tokens):
    """Serving builds every bucket from one guard-free trace except the buckets
    shape_variants proves that trace's shape guards reject. A trace at 48 or
    64 tokens must build exactly the configuration's 48 and 64 buckets, and a trace
    on any other path must refuse both, so no bucket inherits another
    bucket's merge."""
    from vllm_torchtpu.compilation import shape_variants

    sizes = _config_sizes(monkeypatch)
    ran, shape_env = _guard_free_shape_env(monkeypatch, tokens)
    expected = _expected_path(tokens)
    assert expected is None or ran == expected, (tokens, ran)
    assert shape_env is not None
    built = {
        s for s in sizes if shape_variants.unsupported_reason(shape_env, s) is None
    }
    assert tokens in built, (tokens, sorted(built))
    if tokens in (48, 64):
        assert built == {48, 64}, (tokens, sorted(built))
    else:
        assert not built & {48, 64}, (tokens, sorted(built))
