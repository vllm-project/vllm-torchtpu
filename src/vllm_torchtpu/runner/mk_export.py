"""The cut step's lowered module kept in a folder or under a gs:// prefix, so
a later bind of the same step skips its trace and lowering (tens of minutes
for the 22 parts).

torch_tpu's ``JaxCallable`` lowers its function through ``jax.export`` at the
first call and reads four things of the result: ``mlir_module()`` (its
fingerprint), ``mlir_module_serialized`` (what it compiles), ``out_avals`` and
``out_tree``. ``StoredStep`` carries those four, without jax's flatbuffers
serialization (an optional dependency).
"""

import hashlib
import importlib
import json
import os
import time
import urllib.error
from typing import Any

import jax


class StoredStep:
    """The parts of a ``jax.export.Exported`` torch_tpu's callable reads."""

    def __init__(self, blob: bytes, out_avals, out_tree) -> None:
        self.mlir_module_serialized = blob
        self.out_avals = tuple(out_avals)
        self.out_tree = out_tree

    def mlir_module(self) -> str:
        # As Exported.mlir_module() reads its portable artifact (jax 0.11.2).
        from jax._src.interpreters import mlir
        from jax._src.lib import _jax

        with mlir.make_ir_context():
            module = _jax.mlir.deserialize_portable_artifact(
                self.mlir_module_serialized
            )
            return mlir.module_to_string(module)


def export_step(
    jit_fn, avals, check=None, writes=None
) -> tuple[StoredStep, dict[str, float], Any]:
    """Traces and lowers ``jit_fn`` once for TPU as ``jax.export.export`` does
    under torch_tpu's settings (jax 0.11.2), with ``check`` and ``writes`` run
    on the jaxpr between the trace and the lowering. Returns the stored step,
    the phase times and what ``writes`` gives (None without it)."""
    from jax._src import config as jax_config
    from jax._src.export import _export
    from jax._src.interpreters import mlir

    times: dict[str, float] = {}
    with jax_config.export_ignore_forward_compatibility(True):
        t = time.monotonic()
        traced = jit_fn.trace(*avals)
        times["trace_s"] = round(time.monotonic() - t, 1)
        if check is not None:
            check(traced.jaxpr)
        record = None
        if writes is not None:
            t = time.monotonic()
            record = writes(traced.jaxpr)
            times["writes_s"] = round(time.monotonic() - t, 1)
        t = time.monotonic()
        lowered = traced.lower(
            lowering_platforms=("tpu",),
            _private_parameters=mlir.LoweringParameters(
                for_export=True,
                hoist_constants_as_args=False,
                export_ignore_forward_compatibility=True,
            ),
        )
        exp = _export._export_lowered(
            lowered,
            traced.jaxpr,
            traced.fun_name,
            disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
        )
        times["lower_s"] = round(time.monotonic() - t, 1)
    stored = StoredStep(exp.mlir_module_serialized, exp.out_avals, exp.out_tree)
    return stored, times, record


def key(inputs: dict[str, Any]) -> str:
    """The stored step's name: a hash of everything its module depends on."""
    blob = json.dumps(inputs, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


# Exos pods reach GCS through this mount (their network has no route to the
# GCE metadata server the direct reads take their token from).
EXOS_GCS = "/exos/gcs"


def local_gcs(uri: str) -> str:
    """``uri`` as a path under the Exos GCS mount where there is one, else as
    given."""
    if uri.startswith("gs://") and os.path.isdir(EXOS_GCS):
        return os.path.join(EXOS_GCS, uri[len("gs://") :])
    return uri


def _create(path: str, data: bytes) -> bool:
    """Writes ``path`` only where no object or file holds it yet (a gs://
    upload with ifGenerationMatch=0; a local file linked into place); False
    where one already does, which is left as it is."""
    path = local_gcs(path)
    if path.startswith("gs://"):
        import urllib.parse

        gcs = importlib.import_module("bottomup.weights.gcs")
        b, o = gcs._split(path)
        try:
            gcs._req(
                f"https://storage.googleapis.com/upload/storage/v1/b/{b}/o?"
                f"uploadType=media&ifGenerationMatch=0&name="
                f"{urllib.parse.quote(o, safe='')}",
                {"Content-Type": "application/octet-stream"},
                data=data,
                method="POST",
            )
        except urllib.error.HTTPError as e:
            if e.code == 412:
                return False
            raise
        return True
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    try:
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        os.unlink(tmp)
    return True


def _read(path: str) -> bytes | None:
    path = local_gcs(path)
    if path.startswith("gs://"):
        try:
            return importlib.import_module("bottomup.weights.gcs").read(path)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def save(folder: str, name: str, step: StoredStep, meta: dict[str, Any]) -> bool:
    """Writes the module, then its sidecar, to a local folder or a gs://
    prefix, each once: where another bind stored the same key first (two
    lowerings of one step differ in their debug locations), its pair is kept
    and False returned. A reader takes the pair only once the sidecar is
    there."""
    if not local_gcs(folder).startswith("gs://"):
        os.makedirs(local_gcs(folder), exist_ok=True)
    base = f"{folder.rstrip('/')}/{name}"
    if not _create(base + ".mlirbc", step.mlir_module_serialized):
        return False
    tree = step.out_tree.unflatten(list(range(step.out_tree.num_leaves)))
    meta = dict(
        meta,
        bytes=len(step.mlir_module_serialized),
        out_avals=[[list(a.shape), str(a.dtype)] for a in step.out_avals],
        out_kind=type(tree).__name__,
    )
    _create(base + ".json", json.dumps(meta).encode())
    return True


def load(folder: str, name: str) -> tuple[StoredStep, dict[str, Any]] | None:
    """The stored step and its sidecar, or None when there is none whole."""
    import jax.numpy as jnp

    base = f"{folder.rstrip('/')}/{name}"
    side = _read(base + ".json")
    if side is None:
        return None
    meta = json.loads(side)
    blob = _read(base + ".mlirbc")
    if blob is None or len(blob) != meta["bytes"]:
        return None
    out_avals = [
        jax.core.ShapedArray(tuple(s), jnp.dtype(d)) for s, d in meta["out_avals"]
    ]
    kind = {"tuple": tuple, "list": list}[meta["out_kind"]]
    out_tree = jax.tree_util.tree_structure(kind(range(len(out_avals))))
    return StoredStep(blob, out_avals, out_tree), meta
