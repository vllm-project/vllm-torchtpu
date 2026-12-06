"""The cut op's stored step: the module export_step lowers is the one
jax.export.export gives torch_tpu's callable, and save/load keep it whole."""

import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.runner import mk_export  # noqa: E402


def _fn():
    mesh = Mesh(np.array(jax.devices()[:1]), ("d",))
    sh = NamedSharding(mesh, P("d"))
    fn = jax.jit(
        lambda a, b: (a + 1, (b * 2).astype(jnp.bfloat16)),
        donate_argnums=(0,),
        out_shardings=(sh, sh),
        keep_unused=True,
    )
    avals = [
        jax.ShapeDtypeStruct((16, 8), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((16, 4), jnp.int32, sharding=sh),
    ]
    return fn, avals


def test_export_step_is_jax_export():
    fn, avals = _fn()
    seen = []
    stored, times, record = mk_export.export_step(fn, avals, check=seen.append)
    with jax._src.config.export_ignore_forward_compatibility(True):
        ref = jax.export.export(
            fn,
            platforms=["tpu"],
            disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
        )(*avals)
    assert stored.mlir_module_serialized == ref.mlir_module_serialized
    assert stored.mlir_module() == ref.mlir_module()
    assert [(a.shape, a.dtype) for a in stored.out_avals] == [
        (a.shape, a.dtype) for a in ref.out_avals
    ]
    assert stored.out_tree == ref.out_tree
    assert len(seen) == 1 and set(times) == {"trace_s", "lower_s"}
    assert record is None


def test_export_step_returns_the_writes_hooks_record():
    """The writes hook runs once on the jaxpr the check reads, between the
    trace and the lowering, and export_step returns what it gives; the module
    is the one lowered without it."""
    fn, avals = _fn()
    checked, hooked = [], []

    def writes(jaxpr):
        hooked.append(jaxpr)
        return {"source": "build", "written": {"a": [1, 0]}}

    stored, times, record = mk_export.export_step(
        fn, avals, check=checked.append, writes=writes
    )
    assert record == {"source": "build", "written": {"a": [1, 0]}}
    assert len(hooked) == 1 and hooked[0] is checked[0]
    assert set(times) == {"trace_s", "writes_s", "lower_s"}
    plain, _, _ = mk_export.export_step(fn, avals)
    assert stored.mlir_module() == plain.mlir_module()


def test_save_load_round_trip(tmp_path):
    fn, avals = _fn()
    stored, _, _ = mk_export.export_step(fn, avals)
    name = mk_export.key({"rev": "x", "avals": [[16, 8]]})
    assert mk_export.load(str(tmp_path), name) is None
    mk_export.save(str(tmp_path), name, stored, {"side_effects": "checked"})
    got, meta = mk_export.load(str(tmp_path), name)
    assert got.mlir_module_serialized == stored.mlir_module_serialized
    assert [(a.shape, a.dtype) for a in got.out_avals] == [
        (a.shape, a.dtype) for a in stored.out_avals
    ]
    assert got.out_tree == stored.out_tree
    assert meta["side_effects"] == "checked"
    # A module cut short is not taken.
    with open(tmp_path / f"{name}.mlirbc", "r+b") as f:
        f.truncate(10)
    assert mk_export.load(str(tmp_path), name) is None


def test_save_is_write_once(tmp_path):
    """A second save of the same key (another bind's lowering, whose bytes
    differ in their debug locations) keeps the first pair and says so."""
    fn, avals = _fn()
    stored, _, _ = mk_export.export_step(fn, avals)
    name = mk_export.key({"rev": "y", "avals": [[16, 8]]})
    assert mk_export.save(str(tmp_path), name, stored, {"side_effects": "checked"})
    other = mk_export.StoredStep(b"another lowering", stored.out_avals, stored.out_tree)
    assert not mk_export.save(str(tmp_path), name, other, {"side_effects": "on"})
    got, meta = mk_export.load(str(tmp_path), name)
    assert got.mlir_module_serialized == stored.mlir_module_serialized
    assert meta["side_effects"] == "checked"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"{name}.json",
        f"{name}.mlirbc",
    ]
