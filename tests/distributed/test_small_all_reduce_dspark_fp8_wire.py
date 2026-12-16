"""Unit tests for opt-in TPU_DSPARK_SMALL_AR_FP8_WIRE=1 (clip-free E8M0 DSpark ARs)."""

import ast
import os
import sys
import types

import pytest


def _load_should_use_fp8_wire():
    """Import small_all_reduce_op._should_use_fp8_wire without torch_tpu runtime."""
    src_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "src")
    )
    path = os.path.join(
        src_root, "vllm_torchtpu", "distributed", "small_all_reduce_op.py"
    )
    source = open(path).read()
    tree = ast.parse(source)
    return source, tree


def test_dspark_fp8_wire_env_default_off():
    source, tree = _load_should_use_fp8_wire()
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_configured_dspark_fp8_wire" in fn_names
    assert 'os.environ.get("TPU_DSPARK_SMALL_AR_FP8_WIRE", "0")' in source
    assert "DSPARK_FP8_WIRE = False" in source


@pytest.mark.parametrize(
    "mode,dspark_flag,outside_warmup,routed,rows,expected",
    [
        # Default OFF: DSpark (outside_warmup=True) NEVER uses FP8 wire
        ("all_dyn", False, True, False, 384, False),
        ("routed_dyn", False, True, False, 384, False),
        ("all", False, True, False, 384, False),
        # Opt-in ON with clip-free E8M0 dynamic modes: DSpark uses E8M0 FP8 wire
        ("all_dyn", True, True, False, 320, True),
        ("all_dyn", True, True, False, 384, True),
        ("all_dyn", True, True, False, 576, True),
        ("routed_dyn", True, True, False, 384, True),
        # Static-scale modes NEVER fire on DSpark even if TPU_DSPARK_SMALL_AR_FP8_WIRE=1
        ("all", True, True, False, 384, False),
        ("routed", True, True, False, 384, False),
        ("off", True, True, False, 384, False),
        # Respects min_rows=128 and rows % 8 == 0
        ("all_dyn", True, True, False, 64, False),
        ("all_dyn", True, True, False, 130, False),
        # Backbone (outside_warmup=False) unaffected
        ("all_dyn", False, False, False, 256, True),
        ("routed_dyn", True, False, False, 256, False),
        ("routed_dyn", True, False, True, 256, True),
    ],
)
def test_should_use_fp8_wire_gating_matrix(
    mode, dspark_flag, outside_warmup, routed, rows, expected
):
    source, tree = _load_should_use_fp8_wire()
    # Extract just _should_use_fp8_wire and execute in an isolated namespace
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_should_use_fp8_wire"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {
        "_AR_FP8_OP": object() if mode != "off" else None,
        "FP8_WIRE_MODE": mode,
        "FP8_WIRE_MIN_ROWS": 128,
        "DSPARK_FP8_WIRE": dspark_flag,
        "_ALLOW_OUTSIDE_WARMUP": outside_warmup,
    }
    exec(compile(mod, "small_all_reduce_op.py", "exec"), ns)
    assert ns["_should_use_fp8_wire"](rows, routed=routed) is expected
