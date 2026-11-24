# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Repacked layout of the routed experts: repack, loader jobs, config (no TPU)."""

from pathlib import Path

import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.config import AGGREGATE_PREFILL, KernelConfig
from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as layout

pytestmark = pytest.mark.cpu_test

LAYERS, EXPERTS_UNDER_TEST = 2, 3


def _native(rng, layers=LAYERS, experts=EXPERTS_UNDER_TEST):
    k, ws = layout.K, layout.WS
    gate_up = rng.integers(
        0, 2**32, (layers, experts, k // 8, 2 * layout.NSL * ws), dtype=np.uint32
    )
    gate_up_scales = rng.integers(
        100, 140, (layers, experts, k // 32, 2 * layout.NSL * ws), dtype=np.uint8
    )
    down = rng.integers(
        0, 2**32, (layers, experts, layout.NSL * ws // 8, k), dtype=np.uint32
    )
    down_scales = rng.integers(
        100, 140, (layers, experts, layout.NSL * ws // 32, k), dtype=np.uint8
    )
    return gate_up, gate_up_scales, down, down_scales


def _unpack_bytes(rows, blocks):
    """Inverse of the byte-major packing: u32 rows -> u8 rows, natural order."""
    return np.concatenate(
        [((rows >> (8 * j)) & 0xFF).astype(np.uint8) for j in range(4)], axis=-2
    )[..., :blocks, :]


def _unpack_exponents(rows):
    """Inverse of the exponent packing: u32 rows -> u8 rows, natural order."""
    return np.concatenate(
        [(rows >> 23) & 0xFF, rows & 0xFF, (rows >> 9) & 0xFF], axis=-2
    ).astype(np.uint8)


def test_repack_gate_up_round_trips():
    rng = np.random.default_rng(0)
    gate_up, scales, _, _ = _native(rng)
    out = layout.repack_gate_up(gate_up, scales)
    assert out.shape == (
        LAYERS,
        EXPERTS_UNDER_TEST,
        *layout.repacked_gate_up_shape(1)[1:],
    )
    assert out.dtype == np.uint32
    ws, k = layout.WS, layout.K
    for h in range(layout.NSL):
        gate, up = (
            slice(h * ws, (h + 1) * ws),
            slice(layout.NSL * ws + h * ws, layout.NSL * ws + (h + 1) * ws),
        )
        entry = out[:, :, h]
        np.testing.assert_array_equal(entry[:, :, : k // 8, :ws], gate_up[..., gate])
        np.testing.assert_array_equal(entry[:, :, : k // 8, ws:], gate_up[..., up])
        for half, cols in ((slice(0, ws), gate), (slice(ws, 2 * ws), up)):
            rows = entry[:, :, k // 8 :, half]
            np.testing.assert_array_equal(
                _unpack_bytes(rows, layout.GU_BLOCKS), scales[..., cols]
            )
            unused = rows[:, :, layout.GU_BLOCKS - 3 * layout.GU_SCALE_ROWS :] >> 24
            assert not unused.any()  # the last byte past the last block stays zero


def test_repack_down_round_trips():
    rng = np.random.default_rng(1)
    _, _, down, scales = _native(rng)
    out = layout.repack_down(down, scales)
    assert out.shape == (LAYERS, EXPERTS_UNDER_TEST, *layout.repacked_down_shape(1)[1:])
    packed_rows = layout.NSL * layout.WS // 8
    np.testing.assert_array_equal(out[:, :, :packed_rows], down)
    rows = out[:, :, packed_rows:]
    np.testing.assert_array_equal(_unpack_exponents(rows), scales)
    assert not (rows & ~np.uint32(0x7F81FEFF)).any()  # other bits stay zero


def test_scale_rows_expand_to_the_f32_multipliers():
    """The kernel's contract (routed_expert_stream._expand_scales): a mask and a
    shift turn the scale rows into the f32 whose exponent field is the E8M0 byte,
    row b for natural block b."""
    e = np.arange(256, dtype=np.uint8)
    multiplier = (e.astype(np.uint32) << 23).view(np.float32)
    gate_up = np.resize(e, (1, layout.GU_BLOCKS, 1))
    rows = layout._pack_bytes(gate_up, layout.GU_SCALE_ROWS)[0]
    expanded = [
        ((rows & np.uint32(0xFF << (8 * j))) << (23 - 8 * j))
        if j < 3
        else ((rows & np.uint32(0xFF << 24)) >> 1)
        for j in range(4)
    ]
    expanded = np.concatenate(expanded)[: layout.GU_BLOCKS].view(np.float32)
    np.testing.assert_array_equal(expanded, multiplier[gate_up[0]])
    down = np.resize(e[::-1], (1, layout.NSL * layout.DN_BLOCKS, 1))
    rows = layout._pack_exponents(down, layout.DN_SCALE_ROWS)[0]
    expanded = np.concatenate(
        [
            rows & np.uint32(0xFF << 23),
            rows << np.uint32(23),
            (rows >> 9) << np.uint32(23),
        ]
    )
    np.testing.assert_array_equal(expanded.view(np.float32), multiplier[down[0]])


class _FakeRankDir:
    """A pre-shard rank directory: two layer files for gate/up, one for the rest."""

    path = Path("/fake")

    def __init__(self, arrays):
        gate_up, gate_up_scales, down, down_scales = arrays
        layers, experts = gate_up.shape[:2]
        self.store = {
            "gu.bin": gate_up,
            "gus.bin": gate_up_scales,
            "down.bin": down,
            "ds.bin": down_scales,
        }
        half = layers // 2

        def family(file, array, ranges):
            return {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "files": [file]
                if len(ranges) == 1
                else [f"{file}.{i}" for i in range(len(ranges))],
                "layer_ranges": ranges,
            }

        self.specs = {
            "expert_gu": family("gu.bin", gate_up, [(0, half), (half, layers)]),
            "expert_gus": family("gus.bin", gate_up_scales, [(0, layers)]),
            "expert_down": family("down.bin", down, [(0, layers)]),
            "expert_ds": family("ds.bin", down_scales, [(0, layers)]),
        }
        self.store.update({"gu.bin.0": gate_up[:half], "gu.bin.1": gate_up[half:]})

    def spec(self, name):
        return self.specs[name]


def _fake_readers(rank_dir):
    def read_into(path, offset, out):
        name = Path(path).name
        part = rank_dir.store[name]
        assert offset == 0 and part.shape == out.shape, (name, part.shape, out.shape)
        out[...] = part
        return out

    def read_array(path, offset, shape, dtype):
        flat = rank_dir.store[Path(path).name].reshape(-1)
        count = int(np.prod(shape))
        return flat[
            offset // np.dtype(dtype).itemsize : offset // np.dtype(dtype).itemsize
            + count
        ].reshape(shape)

    return read_into, read_array


def test_repack_jobs_cover_every_family_repacked(monkeypatch):
    monkeypatch.setattr(layout, "EXPERTS", EXPERTS_UNDER_TEST)
    rng = np.random.default_rng(2)
    arrays = _native(rng)
    rank_dir = _FakeRankDir(arrays)
    read_into, read_array = _fake_readers(rank_dir)
    jobs = list(layout.repack_jobs(rank_dir, read_into, read_array, np.dtype))
    labels = [label for label, _, _ in jobs]
    assert labels == [
        "expert_gu@0/2",
        "expert_gu@1/2",
        "expert_down@0/1",
        "expert_gus@0/1",
        "expert_ds@0/1",
    ]
    repack_gate_up = np.concatenate(
        [reader() for label, _, reader in jobs if label.startswith("expert_gu@")]
    )
    np.testing.assert_array_equal(
        repack_gate_up, layout.repack_gate_up(arrays[0], arrays[1])
    )
    repack_down = next(
        reader() for label, _, reader in jobs if label.startswith("expert_down@")
    )
    np.testing.assert_array_equal(repack_down, layout.repack_down(arrays[2], arrays[3]))
    for label, nbytes, reader in jobs:
        if label.startswith("expert_gus") or label.startswith("expert_ds"):
            placeholder = reader()
            assert placeholder.shape == (
                LAYERS,
                EXPERTS_UNDER_TEST,
                *layout.PLACEHOLDER_SCALE_SHAPE,
            )
            assert (
                placeholder.dtype == np.uint8
                and (placeholder == layout.PLACEHOLDER_SCALE_VALUE).all()
            )
        assert nbytes > 0


def test_stream_by_default_repacked_unless_prefill_shares_experts():
    assert KernelConfig().routed_expert_stream and KernelConfig().routed_expert_repacked
    assert not KernelConfig(routed_expert_fp8_activations=False).routed_expert_stream
    shared = KernelConfig(prefill_expert_parallel=8, **AGGREGATE_PREFILL)
    assert shared.routed_expert_stream and not shared.routed_expert_repacked


def test_config_digests():
    # where the new stream is off, the digest is the one from before the routed
    # expert fields existed: they change no kernel there
    off = {"routed_expert_fp8_activations": False}
    assert KernelConfig(**off).key() == KernelConfig(**off, routed_expert_slots=4).key()
    base = KernelConfig()
    assert KernelConfig(routed_expert_fp8_activations=False).key() != base.key()
    assert base.key() != KernelConfig(routed_expert_slots=4).key()


def test_config_validation():
    with pytest.raises(ValueError, match="routed_expert_slots"):
        KernelConfig(routed_expert_slots=2)


def test_config_override_parsing():
    config = KernelConfig().replace(
        routed_expert_slots="4", routed_expert_fp8_activations="false"
    )
    assert (config.routed_expert_slots, config.routed_expert_fp8_activations) == (
        4,
        False,
    )
    assert not config.routed_expert_stream


def test_repacked_dimensions_match_the_stream_contract():
    assert layout.repacked_gate_up_shape() == (112, 2, 480, 768)
    assert layout.repacked_down_shape() == (112, 104, 3584)
    assert (layout.GU_BLOCKS, layout.DN_BLOCKS) == (112, 12)
    assert layout.GU_ROWS - layout.K // 8 == layout.GU_SCALE_ROWS
    assert layout.DN_ROWS - layout.NSL * layout.WS // 8 == layout.DN_SCALE_ROWS


def test_repack_jobs_reject_other_expert_shapes(monkeypatch):
    monkeypatch.setattr(layout, "EXPERTS", EXPERTS_UNDER_TEST)
    arrays = list(_native(np.random.default_rng(3)))
    arrays[0] = arrays[0][:, :, :, : arrays[0].shape[-1] // 2]  # a narrower gate/up
    rank_dir = _FakeRankDir(tuple(arrays))
    with pytest.raises(ValueError, match="new routed expert stream supports"):
        list(layout.repack_jobs(rank_dir, *_fake_readers(rank_dir), np.dtype))


@pytest.mark.parametrize("last_has_tokens", [False, True])
def test_visit_list_leaves_a_valid_expert_after_its_last_visit(last_has_tokens):
    """The direct-token visit list's entry after its last visit, from which the
    last visit stages the next visit's rows, is a local expert id whatever the
    scoped SMEM held before (Pallas interpret mode)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    m, width = 96, 96 * 8 + 128
    experts = [3, 50] + ([layout.EXPERTS - 1] if last_has_tokens else [])
    tokens = np.zeros((stream._token_rows(m), 128), np.int32)
    tokens[m, experts] = 1

    def kernel(tokens_ref, out_ref, table_smem):
        @pl.loop(0, layout.EXPERTS + 1)
        def stale(c):  # what an earlier scope left in the SMEM
            table_smem[3, c] = jnp.int32(5 << 16)

        stream._visit_list(tokens_ref, table_smem, m)
        visits = table_smem[5, 0]
        out_ref[0] = visits
        out_ref[1] = table_smem[3, visits]

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    visits, after = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((2,), jnp.int32),
        in_specs=[smem],
        out_specs=smem,
        scratch_shapes=[pltpu.SMEM((8, width), jnp.int32)],
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(tokens))
    assert int(visits) == len(experts)
    assert 0 <= int(after) < layout.EXPERTS
