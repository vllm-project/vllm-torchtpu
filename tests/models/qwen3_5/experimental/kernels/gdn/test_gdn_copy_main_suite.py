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
"""Main's fused Conv1D-GDN v3 kernel tests, run against the Qwen3.8-2.4T
decode copy, and the copy's verify-window tiles in main's tile-selection
checks.

Main's GDN v3 test classes read the kernel package from their class attribute
`kernel` (tests/kernels/gdn/v3/kernel_package.py). Every such class of the
modules below is subclassed here with the copy's package, as
tests/models/qwen3_5/test_qwen3_5_gdn_main_suite.py does for the Qwen3.5 copy,
so the copy is held to the same checks. The copy has no KDA (`has_kda=False`):
it has no compute_kda.py and refuses AttentionMode.KDA before any work, so
main's one KDA check is left out for it. The subclass of the tile-selection
class also runs `_WindowTileSelection`: the declared VMEM of window_tile and
two-slot verify tiles, and the decode tiles dynamic tiling picks for them.
"""

import importlib.util
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from tests.kernels import (
    test_gdn_attention_v3,
    test_gdn_pooled_prefill_parity,
    test_v3_pool_state_seam,
)
from tests.kernels.gdn.v3 import kernel_package, test_prefill_ckpt_metadata
from tests.kernels.gdn.v3.vmem_test_utils import (
    get_vmem_declared_bytes,
    weight_refs_vmem_bytes,
)

COPY_PACKAGE = "vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn"
COPY = kernel_package.GdnKernel(COPY_PACKAGE, has_kda=False)

MAIN_SUITES = (
    test_gdn_attention_v3,
    test_v3_pool_state_seam,
    test_gdn_pooled_prefill_parity,
    test_prefill_ckpt_metadata,
)


class _WindowTileSelection:
    """Main's tile-selection checks for the verify tiles that only the copy
    builds: window_tile's and two-slot checkpoints'."""

    def test_window_tile_vmem_declared_bytes_match_create_allocs(self) -> None:
        """0 B delta between declared VMEM bytes and create_allocs for verify
        tiles that window_tile computes, with its scratches, and two-slot
        verify tiles, whose conv tiles also hold the window's tokens, with
        window_tile's replay scratches."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            d_k = d_v = 128
            kernel_size = 4
            tpu_info = pltpu.get_tpu_info()
            num_lanes = tpu_info.num_lanes
            num_sublanes = tpu_info.num_sublanes
            f32 = jnp.dtype(jnp.float32)
            bf16 = jnp.dtype(jnp.bfloat16)
            dummy_meta = self.kernel.memory_ref.MetadataRef(
                num_tiles=None,
                p_id_to_s_idx=None,
                p_id_to_r_base=None,
                p_id_to_r_size=None,
                p_id_is_first_tile=None,
                p_id_is_last_tile=None,
                s_idx_has_initial_state=None,
                s_idx_to_state_indices=None,
                s_idx_to_read_offset=None,
                s_idx_to_ckpt_indices=None,
            )
            batched = self.kernel.config.GDNMode.BATCHED
            two_slot = dict(window_tile=True, two_slot_ckpts=True, is_shared=True)
            cases = [
                (batched, 4, 32, 4, 4, dict(window_tile=True)),
                (batched, 8, 24, 4, 3, dict(window_tile=True)),
                (batched, 4, 32, 4, 4, two_slot),
                (batched, 8, 24, 4, 3, two_slot),
                # No window_tile: inner_kernel's verify tile.
                (batched, 2, 8, 8, 4, {}),
            ]
            for mode, n_kq, n_v, tile_size, window_size, options in cases:
                dim_size = 2 * n_kq * d_k + n_v * d_v
                cfg = self.kernel.config.GDNConfig(
                    mode=mode,
                    dtypes=self.kernel.config.Dtypes(
                        act_in=f32,
                        act_out=bf16,
                        compute=f32,
                        recurrent_state=f32,
                        conv_state=f32,
                    ),
                    batch_size=512,
                    dim_size=dim_size,
                    kernel_size=kernel_size,
                    tile_size=tile_size,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    attention_mode=self.kernel.config.AttentionMode.GDN,
                    window_size=window_size,
                    **options,
                )
                self.assertEqual(cfg.per_head_windows, bool(options))
                allocs = self.kernel.memory_ref.create_allocs(
                    metadata_ref=dummy_meta,
                    qkv_ref=f32,
                    b_ref=f32,
                    a_ref=f32,
                    out_ref=bf16,
                    conv_state_ref=f32,
                    recurrent_state_ref=f32,
                    cfg=cfg,
                )
                alloc_bytes = sum(
                    int(np.prod(a.window_ref.shape))
                    * jnp.dtype(a.window_ref.dtype).itemsize
                    for a in allocs
                    if a.window_ref is not None
                )
                scratch_bytes = sum(
                    int(np.prod(s.shape)) * jnp.dtype(s.dtype).itemsize
                    for s in jax.tree.leaves(cfg.get_scratch_shape_dict())
                )
                weights_bytes = weight_refs_vmem_bytes(
                    cfg, num_lanes, num_sublanes, kernel=self.kernel
                )
                declared = get_vmem_declared_bytes(
                    cfg,
                    conv_state_dim_size=dim_size,
                    num_lanes=num_lanes,
                    num_sublanes=num_sublanes,
                    kernel=self.kernel,
                )
                self.assertEqual(declared, alloc_bytes + scratch_bytes + weights_bytes)

    def test_window_tile_estimate_counts_its_scratches(self) -> None:
        """With window_tile, the decode estimate adds its dense conv inputs and
        conv weights and counts its head states instead of the working state;
        heads it does not take keep the estimate. At three head groups, an
        fp32 state and 3-token windows that halves the decode tile."""
        config, tiling = self.kernel.config, self.kernel.tiling
        d_k = d_v = 128
        kernel_size = 4
        f32 = jnp.dtype(jnp.float32)
        bf16 = jnp.dtype(jnp.bfloat16)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            num_lanes = pltpu.get_tpu_info().num_lanes
            # (n_kq, n_v, window, tile, recurrent state bytes, window_tile fits)
            cases = [
                (4, 32, 4, 4, 2, True),
                (8, 24, 3, 2, 4, True),
                (2, 8, 4, 4, 4, False),  # 12 qkv rows fill no whole registers
            ]
            for n_kq, n_v, window, tile_b, rec_state_bytes, fits in cases:
                dim = 2 * n_kq * d_k + n_v * d_v
                off, on = (
                    tiling.get_vmem_estimate_bytes(
                        tile_b=tile_b,
                        chunk_sz=window,
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d_k,
                        d_v=d_v,
                        kernel_size=kernel_size,
                        act_out_bytes=bf16.itemsize,
                        rec_state_bytes=rec_state_bytes,
                        num_lanes=num_lanes,
                        conv_state_dim_size=dim,
                        is_decode=True,
                        window_size=window,
                        window_tile=window_tile,
                    )
                    for window_tile in (False, True)
                )
                scratch = (tile_b * (window + kernel_size - 1) + kernel_size + 1) * dim
                with self.subTest(n_kq=n_kq, n_v=n_v):
                    self.assertEqual(on - off, scratch * 4 if fits else 0)

            n_kq, n_v, window, num_seqs = 8, 24, 3, 24
            dim = 2 * n_kq * d_k + n_v * d_v
            tiles = [
                tiling.get_tile_sizes(
                    batch_size=num_seqs * window,
                    num_seqs=num_seqs,
                    padded_batch_size=num_seqs * window,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    conv_state_dim_size=dim,
                    act_out_dtype=bf16,
                    recurrent_state_dtype=f32,
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(
                        window
                    ),
                    mixed_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(),
                    window_size=window,
                    window_tile=window_tile,
                )[0]
                for window_tile in (False, True)
            ]
        self.assertEqual(tiles, [4, 2])

    def test_two_slot_decode_tile_fits_the_vmem_limit(self) -> None:
        """Dynamic tiling sizes two-slot verify tiles by what they declare:
        three head groups with an fp32 state and 3-token windows (Qwen3.5/3.6
        27B at TP2) need 61.7 MB in tiles of 4 sequences, over the limit. With
        5-token windows two-slot tiles hold 4 states per sequence instead of
        6, so 4 kq / 32 v heads with a bf16 state fit 4 sequences, not 2."""
        config, tiling = self.kernel.config, self.kernel.tiling
        d_k = d_v = 128
        n_kq, n_v, kernel_size, window, num_seqs = 8, 24, 4, 3, 24
        dim = 2 * n_kq * d_k + n_v * d_v
        f32 = jnp.dtype(jnp.float32)
        bf16 = jnp.dtype(jnp.bfloat16)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )

        def decode_tile(n_kq, n_v, window, num_seqs, state_dtype, two_slot):
            return tiling.get_tile_sizes(
                batch_size=num_seqs * window,
                num_seqs=num_seqs,
                padded_batch_size=num_seqs * window,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=2 * n_kq * d_k + n_v * d_v,
                act_out_dtype=bf16,
                recurrent_state_dtype=state_dtype,
                num_lanes=pltpu.get_tpu_info().num_lanes,
                decode_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(
                    window
                ),
                mixed_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(),
                window_size=window,
                window_tile=True,
                two_slot_ckpts=two_slot,
            )[0]

        with use_abstract_mesh(mesh):
            tpu_info = pltpu.get_tpu_info()
            limit = config.GDNConfig.get_tiling_vmem_limit_bytes(window)
            tile = decode_tile(n_kq, n_v, window, num_seqs, f32, True)
            declared = {}
            for tile_size in (tile, 4):
                cfg = config.GDNConfig(
                    mode=config.GDNMode.BATCHED,
                    dtypes=config.Dtypes(
                        act_in=f32,
                        act_out=bf16,
                        compute=f32,
                        recurrent_state=f32,
                        conv_state=f32,
                    ),
                    batch_size=num_seqs * window,
                    dim_size=dim,
                    kernel_size=kernel_size,
                    tile_size=tile_size,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    window_size=window,
                    is_shared=True,
                    window_tile=True,
                    two_slot_ckpts=True,
                )
                declared[tile_size] = get_vmem_declared_bytes(
                    cfg,
                    conv_state_dim_size=dim,
                    num_lanes=tpu_info.num_lanes,
                    num_sublanes=tpu_info.num_sublanes,
                    kernel=self.kernel,
                )
            flipped = [
                decode_tile(4, 32, 5, 32, bf16, two_slot) for two_slot in (False, True)
            ]
        self.assertGreater(declared[4], limit)
        self.assertEqual(tile, 2)
        self.assertLessEqual(declared[tile], limit)
        self.assertEqual(flipped, [2, 4])


def _main_classes(module):
    """The classes of `module` that take the kernel from `kernel`."""
    return [
        cls
        for cls in vars(module).values()
        if inspect.isclass(cls)
        and cls.__module__ == module.__name__
        and cls.__dict__.get("kernel") is kernel_package.V3
    ]


# Checks of the copy's own tiles, added to the copy's subclass of a main class.
_COPY_CHECKS = {
    test_gdn_attention_v3.GDNAttentionTileSelectionTest: _WindowTileSelection
}


def _against_copy(module, base):
    """`base` with the copy's package (and its own checks, `_COPY_CHECKS`),
    and the marks its module gives it."""
    name = (
        f"TestQwen38Copy{base.__name__[4:]}"
        if base.__name__.startswith("Test")
        else f"Qwen38Copy{base.__name__}"
    )
    bases = (_COPY_CHECKS[base], base) if base in _COPY_CHECKS else (base,)
    cls = type(name, bases, {"kernel": COPY, "__module__": __name__})
    marks = getattr(module, "pytestmark", [])
    for mark in marks if isinstance(marks, list) else [marks]:
        cls = mark(cls)
    return cls


# A module-level fixture of a main suite that its classes use, made visible to
# the subclasses here.
static_tpu_info = test_prefill_ckpt_metadata.static_tpu_info

COPY_CLASSES = {}
for _module in MAIN_SUITES:
    for _base in _main_classes(_module):
        _cls = _against_copy(_module, _base)
        COPY_CLASSES[_cls.__name__] = _cls
        globals()[_cls.__name__] = _cls
del _module, _base, _cls


def test_every_main_class_runs_against_the_copy():
    expected = {
        (module.__name__, cls.__name__)
        for module in MAIN_SUITES
        for cls in _main_classes(module)
    }
    covered = {
        (cls.__bases__[-1].__module__, cls.__bases__[-1].__name__)
        for cls in COPY_CLASSES.values()
    }
    assert covered == expected
    for cls in COPY_CLASSES.values():
        assert cls.kernel is COPY
        assert cls.kernel.wrapper.__name__ == f"{COPY_PACKAGE}.wrapper"
    (tile_selection,) = [
        cls for cls in COPY_CLASSES.values() if _WindowTileSelection in cls.__bases__
    ]
    assert tile_selection.__bases__[-1] is (
        test_gdn_attention_v3.GDNAttentionTileSelectionTest
    )


def test_the_copy_has_no_kda_module():
    assert COPY.has_kda is False
    assert importlib.util.find_spec(f"{COPY_PACKAGE}.compute_kda") is None


def test_the_copy_refuses_kda_before_any_work():
    # Placeholder operands: the refusal comes before any of them is read.
    x = jnp.zeros((1, 1), jnp.float32)
    idx = jnp.zeros((1,), jnp.int32)
    with pytest.raises(NotImplementedError, match="runs GDN only"):
        COPY.wrapper.fused_conv1d_gdn(
            x,
            x,
            x,
            (x, x),
            x,
            None,
            x,
            x,
            idx,
            idx,
            jnp.zeros((3,), jnp.int32),
            idx,
            n_kq=1,
            n_v=1,
            d_k=1,
            d_v=1,
            kernel_size=1,
            attention_mode=COPY.config.AttentionMode.KDA,
        )
