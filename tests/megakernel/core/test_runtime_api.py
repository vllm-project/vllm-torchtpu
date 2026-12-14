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
"""Unit tests for framework-free `megakernel.core.runtime.step_meta`."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.core import runtime as mk_rt
from vllm_torchtpu.megakernel.core.runtime import (
    JaxStepMetaOps,
    pack_step_meta,
)


def test_runtime_package_ast_and_fresh_import_free_of_vllm_and_torch():
    """`megakernel/core/runtime/*.py` never imports `vllm`/`torch`/`os`."""
    runtime_dir = Path(mk_rt.__file__).parent
    py_files = sorted(runtime_dir.glob("*.py"))
    assert "step_meta.py" in {p.name for p in py_files}

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        assert "qwen" not in src.lower(), f"{py_path.name} mentions Qwen"
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in ("torch", "vllm", "os"), (
                        f"{py_path.name} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in ("torch", "vllm", "os"), (
                    f"{py_path.name} imports from {node.module}"
                )

    code = (
        "import sys; "
        "sys.modules['torch'] = None; "
        "sys.modules['vllm'] = None; "
        "import vllm_torchtpu.megakernel.core.runtime as rt; "
        "assert hasattr(rt, 'BucketPolicy') and hasattr(rt, 'pack_step_meta')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


def test_pack_step_meta_jax():
    """Test `pack_step_meta` over `JaxStepMetaOps` (2-D M-RoPE positions use
    row 0)."""
    ops = JaxStepMetaOps()
    pos_t4 = jnp.asarray([1, 2, 3, 4, 6, 7, 8, 9], dtype=jnp.int32)
    pos_mrope = jnp.stack([pos_t4, pos_t4 + 100, pos_t4 + 200], axis=0)
    ids = jnp.asarray([11, 12, 13, 14, 21, 22, 23, 24], dtype=jnp.int32)
    bt_1d = jnp.asarray([100, 101, 200, 201], dtype=jnp.int32)
    s0 = jnp.asarray([1, 0], dtype=jnp.int32)  # seq 1 inactive (slot 0)
    c0 = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    r0 = jnp.asarray([0, -1, 0, 0, 0, 0], dtype=jnp.int32)
    meta = pack_step_meta(
        ids,
        pos_mrope,
        bt_1d,
        ((s0, c0, r0), (s0, c0, r0), (s0, c0, r0)),
        bucket_t=8,
        tokens_per_seq=4,
        max_pages_per_seq=2,
        has_roff=True,
        use_ckpt_2d=True,
        ops=ops,
    )
    assert meta.ids_b.shape == (8,)
    assert meta.pos_b.shape == (8,)
    np.testing.assert_array_equal(np.asarray(meta.pos_b), [1, 2, 3, 4, 0, 0, 0, 0])
    # The 1-D block table reshapes to one row per sequence (s0 has 2 rows).
    np.testing.assert_array_equal(np.asarray(meta.pt_b), [[100, 101], [200, 201]])
    # Every group: sequence 0's 4 slots, sequence 1 (inactive) masked to 0.
    np.testing.assert_array_equal(
        np.asarray(meta.ckpt_b), [[[1, 2, 3, 4], [0, 0, 0, 0]]] * 3
    )
    assert meta.roff_b.shape == (3, 2)
    np.testing.assert_array_equal(
        np.asarray(meta.ids_b), np.array([11, 12, 13, 14, 0, 0, 0, 0], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        np.asarray(meta.roff_b[:, 0]), np.array([-1, -1, -1], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        np.asarray(meta.roff_b[:, 1]), np.array([0, 0, 0], dtype=np.int32)
    )

    with pytest.raises(ValueError, match="must be divisible by tokens_per_seq"):
        pack_step_meta(
            ids,
            pos_t4,
            bt_1d,
            ((s0, c0, r0), (s0, c0, r0), (s0, c0, r0)),
            bucket_t=6,
            tokens_per_seq=4,
            max_pages_per_seq=2,
            has_roff=False,
            use_ckpt_2d=False,
            ops=ops,
        )


def test_pack_step_meta_t1_read_column_and_1d_table_fallback():
    """`T=1` with a 2-D `c_raw` and `has_roff`: column 0 reads `c[s, roff[s]]`
    (`roff` clipped to the window), column 1 writes the base slot, and only
    negative read offsets are kept. A 1-D table that `s0.shape[0]` doesn't
    divide is reshaped by `max_pages_per_seq`."""
    ops = JaxStepMetaOps()
    s0 = jnp.asarray([1, 5, 7, 0], dtype=jnp.int32)
    c0 = jnp.asarray(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [0, 0, 0, 0]], dtype=jnp.int32
    )
    r0 = jnp.zeros((8,), dtype=jnp.int32).at[1].set(2).at[5].set(9).at[7].set(-1)
    bt_1d = jnp.asarray([10, 11, 12, 20, 21, 22, 30, 31, 32], dtype=jnp.int32)
    kw: dict[str, Any] = dict(
        bucket_t=4, tokens_per_seq=1, max_pages_per_seq=3, has_roff=True, ops=ops
    )
    ids, pos = jnp.arange(1, 5, dtype=jnp.int32), jnp.arange(10, 14, dtype=jnp.int32)
    meta = pack_step_meta(ids, pos, bt_1d, [(s0, c0, r0)], use_ckpt_2d=True, **kw)
    np.testing.assert_array_equal(
        np.asarray(meta.ckpt_b[0]), [[3, 1], [8, 5], [9, 7], [0, 0]]
    )
    np.testing.assert_array_equal(np.asarray(meta.roff_b[0]), [0, 0, -1, 0])
    np.testing.assert_array_equal(
        np.asarray(meta.pt_b), [[10, 11, 12], [20, 21, 22], [30, 31, 32], [0, 0, 0]]
    )
    np.testing.assert_array_equal(np.asarray(meta.ids_b), [1, 2, 3, 0])
    np.testing.assert_array_equal(np.asarray(meta.pos_b), [10, 11, 12, 0])
    # Without the 2-D window the read column is the base slot.
    meta_1d = pack_step_meta(ids, pos, bt_1d, [(s0, c0, r0)], use_ckpt_2d=False, **kw)
    np.testing.assert_array_equal(np.asarray(meta_1d.ckpt_b[0, :, 0]), [1, 5, 7, 0])
    with pytest.raises(ValueError, match="is not divisible by"):
        pack_step_meta(ids, pos, bt_1d[:7], [(s0, c0, r0)], use_ckpt_2d=True, **kw)


def test_pack_step_meta_validate_rejects_duplicate_write_slots():
    """`validate=True` rejects an active `T>1` row without `T` distinct positive
    write slots (concrete inputs only); the check doesn't run otherwise."""
    s_raw = jnp.asarray([1, 2], dtype=jnp.int32)
    c_dup = jnp.asarray([[3, 3], [4, 5]], dtype=jnp.int32)
    r_raw = jnp.zeros((4,), dtype=jnp.int32)

    def pack(c_raw: Any, *, validate: bool) -> Any:
        return pack_step_meta(
            jnp.arange(4, dtype=jnp.int32),
            jnp.arange(4, dtype=jnp.int32),
            jnp.asarray([[7], [8]], dtype=jnp.int32),
            [(s_raw, c_raw, r_raw)],
            bucket_t=4,
            tokens_per_seq=2,
            max_pages_per_seq=1,
            has_roff=True,
            use_ckpt_2d=True,
            validate=validate,
        )

    with pytest.raises(ValueError, match="2 distinct positive checkpoint slots"):
        pack(c_dup, validate=True)
    pack(jnp.asarray([[3, 6], [4, 5]], dtype=jnp.int32), validate=True)
    np.testing.assert_array_equal(
        np.asarray(pack(c_dup, validate=False).ckpt_b[0]), [[3, 3], [4, 5]]
    )
    traced = jax.jit(lambda c: pack(c, validate=True).ckpt_b)(c_dup)
    np.testing.assert_array_equal(np.asarray(traced[0]), [[3, 3], [4, 5]])


def test_jax_step_meta_ops_implements_the_protocol():
    """`JaxStepMetaOps` provides every `StepMetaOps` method."""
    assert isinstance(JaxStepMetaOps(), mk_rt.StepMetaOps)
