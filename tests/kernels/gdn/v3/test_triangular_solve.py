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
"""CPU unit tests for GDN triangular solvers."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import triangular_solve

# TPU7x's chip table (8 sublanes: 32-row FP8 and 16-row bfloat16 tiles) stands
# in for the device. A 16-sublane variant (64- and 32-row tiles) is built from
# it by overriding `num_sublanes`.
_TPU_7X = pltpu.ChipVersion.TPU_7X


def _tpu_info(num_sublanes: int = 8, **overrides) -> pltpu.TpuInfo:
    """TPU7x chip table with `num_sublanes`; `overrides` build invalid cases."""
    info = pltpu.get_tpu_info_for_chip(_TPU_7X, 1)
    return dataclasses.replace(info, num_sublanes=num_sublanes, **overrides)


def _rel_l2(ref: jax.Array, got: jax.Array) -> float:
    r = np.asarray(ref, dtype=np.float32)
    y = np.asarray(got, dtype=np.float32)
    return float(np.linalg.norm(r - y) / (np.linalg.norm(r) + 1e-12))


class TriangularSolveTest(parameterized.TestCase):
    @parameterized.product(chunk=(32, 64, 128), block_size=(8, 16))
    def test_solve_triangular_rhs_matches_linalg_solve(
        self, chunk: int, block_size: int
    ):
        rng = np.random.default_rng(19 + chunk + block_size)
        raw = rng.standard_normal((4, chunk, chunk)).astype(np.float32) * 0.1
        strict_lower = jnp.tril(jnp.asarray(raw), k=-1)
        rhs = jnp.asarray(rng.standard_normal((4, chunk, 32)), dtype=jnp.float32)
        eye = jnp.broadcast_to(jnp.eye(chunk, dtype=jnp.float32), (4, chunk, chunk))
        ref = jnp.linalg.solve(eye + strict_lower, rhs)
        got = triangular_solve.solve_triangular_rhs(strict_lower, rhs, block_size)
        self.assertLessEqual(_rel_l2(ref, got), 1e-5)

    @staticmethod
    def _max_rel_for_dtype(dtype: jnp.dtype) -> float:
        if dtype == jnp.dtype(jnp.bfloat16):
            return 5e-3
        if dtype == jnp.dtype(jnp.float8_e4m3fn):
            return 1.5e-2
        return 2.5e-2

    def _run_block_doubling_case(
        self,
        *,
        chunk: int,
        dtype,
        num_sublanes: int = 8,
        target_block_size: int = 64,
        pad_second_block: bool = False,
        seed: int = 31,
        check_zero_lw_fails: bool = False,
    ) -> None:
        rng = np.random.default_rng(seed + chunk)
        heads = [0, 1]
        v_dim = 64
        dt = jnp.dtype(dtype)
        solver = triangular_solve.BlockDoublingSolver(
            chunk,
            dt,
            tpu_info=_tpu_info(num_sublanes),
            target_block_size=target_block_size,
        )

        d_init: dict[int, jax.Array] = {}
        cs_map: dict[int, dict[int, jax.Array]] = {}
        lw_map: dict[int, jax.Array | None] = {}
        rhs_bf16_map: dict[int, jax.Array] = {}
        refs: dict[int, jax.Array] = {}

        eye = jnp.eye(chunk, dtype=jnp.float32)
        row = np.arange(chunk)[:, None]
        col = np.arange(chunk)[None, :]
        # Slow enough decay that cross-block coupling `lw` contributes ~9% to
        # the solution on chunk >= 128, so dropping it fails the tolerance.
        decay = np.exp(-0.03 * np.maximum(0, row - col)).astype(np.float32)
        for v in heads:
            raw = rng.standard_normal((chunk, chunk)).astype(np.float32) * 0.06
            strict_lower = jnp.tril(jnp.asarray(raw * decay), k=-1)
            rhs = jnp.asarray(rng.standard_normal((chunk, v_dim)), dtype=jnp.float32)
            refs[v] = jnp.linalg.solve(eye + strict_lower, rhs)

            coef = solver.select_block_diag(strict_lower)
            d_init[v] = solver.invert_base_blocks(coef)
            l_s = (strict_lower * jnp.float32(triangular_solve.S_L)).astype(
                jnp.bfloat16
            )
            cs_map[v], lw_map[v] = solver.slice_coupling(l_s)
            rhs_bf16_map[v] = rhs.astype(jnp.bfloat16)

        d_inv_map = solver.double_inverses(d_init, cs_map, heads)
        max_rel = self._max_rel_for_dtype(dt)

        if check_zero_lw_fails:
            lw_zero = {
                v: None if lw is None else jnp.zeros_like(lw)
                for v, lw in lw_map.items()
            }
            solved_zero = solver.solve_blocks(
                dict(d_inv_map),
                lw_zero,
                dict(rhs_bf16_map),
                heads,
                pad_second_block=pad_second_block,
            )
            for v in heads:
                u_zero = sum(
                    limb.astype(jnp.float32) for limb in solved_zero.pop_u_limbs(v)
                ) / jnp.float32(triangular_solve.S_D)
                self.assertGreater(_rel_l2(refs[v], u_zero), max_rel)

        solved = solver.solve_blocks(
            d_inv_map,
            lw_map,
            rhs_bf16_map,
            heads,
            pad_second_block=pad_second_block,
        )
        for v in heads:
            u_limbs = solved.pop_u_limbs(v)
            u_scaled = sum(limb.astype(jnp.float32) for limb in u_limbs)
            u_got = u_scaled / jnp.float32(triangular_solve.S_D)
            self.assertLessEqual(_rel_l2(refs[v], u_got), max_rel)

    @parameterized.product(
        chunk=(32, 64, 128, 256),
        dtype=(jnp.bfloat16, jnp.float8_e4m3fn, jnp.float8_e5m2),
    )
    def test_block_doubling_matches_linalg_solve(self, chunk: int, dtype):
        self._run_block_doubling_case(
            chunk=chunk,
            dtype=dtype,
            check_zero_lw_fails=(chunk == 128),
        )

    @parameterized.parameters(
        (128, 64, True, jnp.bfloat16),
        (128, 64, True, jnp.float8_e4m3fn),
        (64, 32, False, jnp.bfloat16),
        (64, 32, False, jnp.float8_e4m3fn),
        (128, 128, False, jnp.bfloat16),
        (128, 128, False, jnp.float8_e4m3fn),
    )
    def test_block_doubling_non_default_block_and_padded_paths(
        self, chunk: int, target_block_size: int, pad_second_block: bool, dtype
    ):
        self._run_block_doubling_case(
            chunk=chunk,
            dtype=dtype,
            target_block_size=target_block_size,
            pad_second_block=pad_second_block,
            seed=73,
            check_zero_lw_fails=(chunk == 2 * target_block_size),
        )

    @parameterized.product(
        geometry=((64, 64), (128, 64), (256, 64), (128, 128), (256, 128)),
        dtype=(jnp.bfloat16, jnp.float8_e4m3fn),
    )
    def test_block_doubling_16_sublane_matches_linalg_solve(
        self, geometry: tuple[int, int], dtype
    ):
        # 16 sublanes double the tile height, so each geometry mirrors an
        # 8-sublane case at twice the chunk and target block size.
        chunk, target_block_size = geometry
        self._run_block_doubling_case(
            chunk=chunk,
            dtype=dtype,
            num_sublanes=16,
            target_block_size=target_block_size,
            check_zero_lw_fails=(chunk == 2 * target_block_size),
        )

    @parameterized.parameters(
        # 8 sublanes: 32-row FP8 tiles set the chunk rule for both storage dtypes.
        dict(chunk=16, want=False),
        dict(chunk=32, want=True),
        dict(chunk=48, want=False),
        dict(chunk=64, want=True),
        dict(chunk=96, want=False),
        dict(chunk=96, target_block_size=128, want=False),
        dict(chunk=128, want=True),
        dict(chunk=160, want=False),
        dict(chunk=192, want=False),
        dict(chunk=256, want=True),
        dict(chunk=384, target_block_size=512, want=False),
        dict(chunk=128, target_block_size=8, want=False),
        dict(chunk=128, target_block_size=48, want=False),
        dict(chunk=16, dtype=jnp.bfloat16, want=False),
        dict(chunk=32, dtype=jnp.bfloat16, want=True),
        # Invalid hardware sizes.
        dict(chunk=128, num_sublanes=1, want=False),
        dict(chunk=128, num_sublanes=6, want=False),
        dict(chunk=128, num_lanes=96, want=False),
        dict(chunk=32, num_sublanes=32, want=False),
        # 16 sublanes: 64-row FP8 tiles.
        dict(chunk=32, num_sublanes=16, want=False),
        dict(chunk=64, num_sublanes=16, want=True),
        dict(chunk=96, num_sublanes=16, want=False),
        dict(chunk=128, num_sublanes=16, want=True),
        dict(chunk=32, num_sublanes=16, dtype=jnp.bfloat16, want=False),
    )
    def test_supports_block_doubling_chunk_matches_solver_init(
        self,
        chunk: int,
        want: bool,
        target_block_size: int = 64,
        dtype=jnp.float8_e4m3fn,
        **info_overrides,
    ):
        info = _tpu_info(**info_overrides)
        dt = jnp.dtype(dtype)
        self.assertEqual(
            triangular_solve.supports_block_doubling_chunk(
                chunk, tpu_info=info, target_block_size=target_block_size
            ),
            want,
        )
        if not want:
            with self.assertRaises(ValueError):
                triangular_solve.BlockDoublingSolver(
                    chunk, dt, tpu_info=info, target_block_size=target_block_size
                )
        else:
            solver = triangular_solve.BlockDoublingSolver(
                chunk, dt, tpu_info=info, target_block_size=target_block_size
            )
            self.assertEqual(solver.tb, min(target_block_size, chunk))
            self.assertEqual(solver.base_block_size, info.num_sublanes)
            self.assertEqual(solver.tile_rows, info.get_sublane_tiling(dt))

    @parameterized.parameters(
        jnp.float32, jnp.float16, jnp.float8_e8m0fnu, jnp.int8, jnp.uint8
    )
    def test_block_doubling_invalid_dtype_raises(self, bad_dtype):
        with self.assertRaisesRegex(ValueError, "dtype must be"):
            triangular_solve.BlockDoublingSolver(
                64,
                jnp.dtype(bad_dtype),
                tpu_info=_tpu_info(),
                target_block_size=64,
            )


if __name__ == "__main__":
    absltest.main()
