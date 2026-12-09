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
"""The cut step's host compose kept in the engine's compile cache.

`CutOp.bind` builds serving-roofline's `mk_serve.CutServe` for its bucket on
every rank: the cut loop's plans, fits and emits over the step's parts, tens
of minutes of host work a bucket, the same on every rank and on every leg of
one config. `compose` loads it from an entry under
`<VLLM_CACHE_ROOT>/mk_compose` where an earlier bind of the same config, tree
and versions wrote one, and composes it otherwise; a bind that composed writes
the entry once its export key is known (`Composed.save`). The compile cache's
archive carries the folder, so a leg seeded from a job that composed loads it.

An entry is the CutServe pickled without its traced step function and its
builder (`fn`, `prog`); a function pickle cannot name by module and qualified
name is kept as a stub that refuses a call. The bind reads only tables,
specs, roles and forms from it, and takes the lowered module from the export
store (`mk_export`), so an entry is taken only where its export key is stored
there (checked, where the program has side effects off) and is the key
TPU_MK_CUT_EXPECT_KEY names for the bucket.

The entry's name hashes what the compose depends on (`identity`): the config
with each file it names by content, the program tree's code and shared data
by content (`TREE_PARTS`), this wrapper's megakernel modules, the library
versions, the rank count, the index writer, and the builder's environment
words (`ENV_PREFIXES`). Files the
compose opened outside those, and other environment words it read, are kept
in the entry's record and compared when it is loaded. A config whose entry
was written under another name has the first differing field logged.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import hashlib
import importlib
import io
import json
import os
import pickle
import re
import socket
import sys
import time
import types
from typing import Any

from vllm_torchtpu import mk_envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Raised with any change to what an entry holds or how it is named.
FORMAT = 1
FOLDER = "mk_compose"
# The program tree's parts whose files the compose runs or reads (code and
# the data checked in beside it), hashed by content into the entry's name.
TREE_PARTS = ("bottomup", "parasim", "share")
# Environment words under these prefixes are the builder's own; every one set
# is part of the entry's name.
ENV_PREFIXES = ("BOTTOMUP_", "PARASIM_")
# Words the compose reads that name places, jobs and hosts, not programs.
ENV_PLACES = frozenset(
    {
        "CMP_RECORD_ROOT",
        "CDK_OUTPUT_DIR",
        "CDK_JOB_ID",
        "JOB_ID",
        "CMP_JOB",
        "CMP_IMAGE",
        "CMP_REV",
        "CMP_REPO",
        "CMP_WORKTREE",
        "IMAGE_TAG",
        "COMMIT",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "CMP_BANK_PROBE_OUT",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "PYTHONPATH",
        "HOSTS",
        "TPU_WORKER_HOSTNAMES",
        "KUBERNETES_SERVICE_HOST",
        "BATCH_TASK_INDEX",
        "JAX_COMPILATION_CACHE_DIR",
        "TPU_LOG_DIR",
    }
)
# File reads the record leaves out: the tree's parts (in the name), the
# libraries (their versions are), and the host's pseudo file systems.
_SKIP_READS = ("/proc/", "/sys/", "/dev/")
_LIBS = ("jax", "jaxlib", "libtpu", "numpy", "ml_dtypes", "scipy")


def cache_root() -> str | None:
    """vLLM's cache root (VLLM_CACHE_ROOT, as vllm.envs resolves it), None
    where vLLM's envs are not there (no entry is read or written)."""
    try:
        from vllm import envs as venvs

        return os.path.expanduser(venvs.VLLM_CACHE_ROOT)
    except (ImportError, AttributeError):
        return None


def _sha_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


_TREE: dict[str, dict[str, str]] = {}


def tree_digest(root: str) -> dict[str, str]:
    """{part: sha256} of each of the tree's `TREE_PARTS` under `root`, over
    every file's relative path and content (bytecode left out); computed once
    a process."""
    got = _TREE.get(root)
    if got is not None:
        return got
    got = {}
    for part in TREE_PARTS:
        base = os.path.join(root, part)
        if not os.path.isdir(base):
            continue
        h = hashlib.sha256()
        for cur, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for fn in sorted(files):
                if fn.endswith((".pyc", ".pyo")):
                    continue
                p = os.path.join(cur, fn)
                rel = os.path.relpath(p, base)
                if os.path.islink(p):
                    h.update(f"{rel}\0link\0{os.readlink(p)}\0".encode())
                    continue
                h.update(f"{rel}\0{_sha_file(p)}\0".encode())
        got[part] = h.hexdigest()
    _TREE[root] = got
    return got


def config_files(cfg: Any) -> dict[str, str | None]:
    """{path: sha256} of every absolute path the config names that is a file
    (its schedule, forms, specs and served steps)."""
    out: dict[str, str | None] = {}

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, str) and v.startswith("/") and os.path.isfile(v):
            out[v] = _sha_file(v)

    walk(cfg)
    return dict(sorted(out.items()))


def versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    got: dict[str, str | None] = {"python": sys.version.split()[0]}
    for lib in _LIBS:
        try:
            got[lib] = version(lib)
        except PackageNotFoundError:
            got[lib] = None
    return got


def wrapper_digest() -> str:
    """sha256 of this wrapper's megakernel modules (runner/mk_*.py), whose
    code turns the compose into the bind's operands and export key."""
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for fn in sorted(os.listdir(here)):
        if fn.startswith("mk_") and fn.endswith(".py"):
            h.update(f"{fn}\0{_sha_file(os.path.join(here, fn))}\0".encode())
    return h.hexdigest()


def identity(cfg: dict, root: str, ranks: int, writer: str) -> dict:
    """What the compose of `cfg` depends on, short of the files and words it
    reads that only its run shows (the entry's record keeps those)."""
    return {
        "format": FORMAT,
        "config": cfg,
        "config_files": config_files(cfg),
        "tree": tree_digest(root),
        "wrapper": wrapper_digest(),
        "versions": versions(),
        "ranks": int(ranks),
        "writer": writer,
        "env": mk_envs.builder_words(ENV_PREFIXES),
    }


def _name(obj: Any, n: int = 24) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:n]


def first_difference(a: dict, b: dict, path: str = "") -> str | None:
    """The first field (by sorted key path) where `a` and `b` differ, with
    both values shortened; None where they agree."""
    for k in sorted(set(a) | set(b)):
        p = f"{path}.{k}" if path else k
        if k not in a or k not in b:
            return f"{p}: {str(a.get(k))[:80]} -> {str(b.get(k))[:80]}"
        x, y = a[k], b[k]
        if isinstance(x, dict) and isinstance(y, dict):
            d = first_difference(x, y, p)
            if d:
                return d
        elif x != y:
            return f"{p}: {str(x)[:80]} -> {str(y)[:80]}"
    return None


# ---------------------------------------------------------------- the reads


class _Reads:
    """Files opened and environment words read while active (one at a time
    in a process): an audit hook for the opens, installed once, and
    os.environ's item read wrapped for the words. A file the compose opened
    to write (its records, its temporary files) is no input of it."""

    hooked = False
    active: _Reads | None = None

    def __init__(self) -> None:
        self.files: set[str] = set()
        self.written: set[str] = set()
        self.env: dict[str, str | None] = {}

    def inputs(self) -> list[str]:
        return sorted(self.files - self.written)

    @classmethod
    def _audit(cls, event: str, args: tuple) -> None:
        cur = cls.active
        if cur is None or event != "open":
            return
        path, mode = args[0], args[1]
        flags = args[2] if len(args) > 2 else 0
        if not isinstance(path, (str, bytes)):
            return
        p = os.fsdecode(path)
        if mode is not None:
            writes = any(c in str(mode) for c in "wax+")
        else:
            writes = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR))
        (cur.written if writes else cur.files).add(p)

    def __enter__(self) -> _Reads:
        if not _Reads.hooked:
            sys.addaudithook(_Reads._audit)
            _Reads.hooked = True
        self._real = os._Environ.__getitem__
        real, me = self._real, self

        def getitem(env, key):
            try:
                v = real(env, key)
            except KeyError:
                me.env.setdefault(key, None)
                raise
            me.env.setdefault(key, v)
            return v

        os._Environ.__getitem__ = getitem  # pyrefly: ignore[bad-assignment]
        _Reads.active = self
        return self

    def __exit__(self, *exc) -> None:
        _Reads.active = None
        os._Environ.__getitem__ = self._real


def _outside(path: str, root: str) -> bool:
    """Whether a read is one the record keeps: not the tree's parts, not a
    library, not a pseudo file system, and a file."""
    if path.startswith(_SKIP_READS) or not os.path.isfile(path):
        return False
    real = os.path.realpath(path)
    for part in TREE_PARTS:
        if real.startswith(os.path.realpath(os.path.join(root, part)) + os.sep):
            return False
    for base in {sys.prefix, sys.base_prefix} | {
        p for p in sys.path if p.endswith(("site-packages", "dist-packages"))
    }:
        if base and real.startswith(os.path.realpath(base) + os.sep):
            return False
    return not real.endswith((".py", ".pyc", ".so"))


# ---------------------------------------------------------------- pickling


class Dropped:
    """A function (or an object pickle refuses) the entry does not keep;
    calling it raises."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __call__(self, *a, **k):
        raise RuntimeError(f"compose cache: {self.what} is not kept in the entry")

    def __repr__(self) -> str:
        return f"Dropped({self.what!r})"


def _dropped(what: str) -> Dropped:
    return Dropped(what)


def _named(fn: Any) -> bool:
    """Whether pickle can name `fn` by its module and qualified name."""
    qn = getattr(fn, "__qualname__", "")
    mod = sys.modules.get(getattr(fn, "__module__", None) or "")
    if mod is None or "<" in qn:
        return False
    obj: Any = mod
    for part in qn.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return False
    return obj is fn


class _Pickler(pickle.Pickler):
    """Pickles a module by its name, and as a stub every function (or bound
    method of one) pickle cannot name and every object of `stub_types`."""

    def __init__(self, f, stub_types: frozenset[str]) -> None:
        super().__init__(f, protocol=5)
        self.stub_types = stub_types
        self.dropped = 0

    def reducer_override(self, obj):
        if isinstance(obj, types.ModuleType):
            return importlib.import_module, (obj.__name__,)
        fn = obj.__func__ if isinstance(obj, types.MethodType) else obj
        if isinstance(fn, types.FunctionType) and not _named(fn):
            self.dropped += 1
            return _dropped, (getattr(fn, "__qualname__", "function"),)
        t = type(obj)
        if f"{t.__module__}.{t.__qualname__}" in self.stub_types:
            self.dropped += 1
            return _dropped, (f"a {t.__qualname__} object",)
        return NotImplemented


# A type pickle refuses, as its error names it ("cannot pickle 'X' object").
_REFUSED = re.compile(r"cannot pickle '([\w.]+)' object")


def dumps(sv: Any, rounds: int = 6) -> tuple[bytes, int, list[str]]:
    """(pickle, objects stubbed, types stubbed) of `sv` without `fn` and
    `prog`; a type pickle refuses is stubbed and the pickle made again."""
    obj = sv.__class__.__new__(sv.__class__)
    obj.__dict__.update({k: v for k, v in vars(sv).items() if k not in ("fn", "prog")})
    obj.fn = None
    obj.prog = None
    stub: set[str] = set()
    for _ in range(rounds):
        buf = io.BytesIO()
        p = _Pickler(buf, frozenset(stub))
        try:
            p.dump(obj)
            return buf.getvalue(), p.dropped, sorted(stub)
        except TypeError as e:
            m = _REFUSED.search(str(e))
            if not m:
                raise
            name = m.group(1) if "." in m.group(1) else f"builtins.{m.group(1)}"
            if name in stub:
                raise
            stub.add(name)
    raise TypeError(f"compose cache: pickle refuses past {sorted(stub)}")


# ---------------------------------------------------------------- entries


def _create(path: str, data: bytes) -> bool:
    """Writes `path` once (a temporary file linked into place); False where
    it exists already."""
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


@dataclasses.dataclass
class Composed:
    """One bind's compose: where its entry is, whether it was loaded or
    composed (and why), and what `save` writes."""

    rows: int
    folder: str
    name: str
    ident: dict
    source: str = "fresh"
    why: str = ""
    seconds: float = 0.0
    entry_bytes: int = 0
    reads: dict = dataclasses.field(default_factory=dict)
    env_read: dict = dataclasses.field(default_factory=dict)
    attrs: dict | None = None
    side_off: bool | None = None
    saved: str = ""
    # The export key the bind's build computed for this compose (`save`);
    # None until the build hands it over.
    export_key: str | None = None

    def record(self) -> dict:
        """The bind's line: the source, the entry, why it composed and the
        seconds the compose or the load took."""
        out = {
            "source": self.source,
            "entry": self.name,
            "s": round(self.seconds, 1),
        }
        if self.why:
            out["why"] = self.why
        if self.entry_bytes:
            out["bytes"] = self.entry_bytes
        if self.saved:
            out["saved"] = self.saved
        return out

    def save(self, sv: Any, export_key: str) -> None:
        """Keeps the export key the bind's build computed (the bind's
        MK_COMPOSE_CACHE line and digest read it, whether the compose was
        loaded or composed) and writes the entry of a composed bind, once a
        host: the CutServe as the compose left it (attributes the bind set
        after are left out), and its record with the export key. A rank that
        finds another writing or the entry written leaves it; a failure is
        logged, never raised."""
        self.export_key = export_key
        if self.source != "fresh" or self.attrs is None or not self.folder:
            return
        os.makedirs(self.folder, exist_ok=True)
        base = os.path.join(self.folder, self.name)
        lock = base + ".lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            self.saved = "another rank writes it"
            return
        except OSError as e:
            self.saved = f"not written: {e}"
            return
        try:
            os.close(fd)
            if os.path.exists(base + ".json"):
                self.saved = "written before"
                return
            t = time.monotonic()
            obj = sv.__class__.__new__(sv.__class__)
            obj.__dict__.update(self.attrs)
            blob, dropped, stubbed = dumps(obj)
            pickle_s = time.monotonic() - t
            _create(base + ".pkl", blob)
            rec = {
                "identity": self.ident,
                "reads": self.reads,
                "env_read": self.env_read,
                "export_key": export_key,
                "side_off": self.side_off,
                "rows": self.rows,
                "compose_s": round(self.seconds, 1),
                "bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
                "objects_stubbed": dropped,
                "types_stubbed": stubbed,
                "created": datetime.datetime.now(datetime.UTC).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "host": socket.gethostname(),
            }
            _create(base + ".json", json.dumps(rec, default=str).encode())
            self.saved = (
                f"{len(blob)} bytes in {time.monotonic() - t:.1f} s "
                f"(pickle {pickle_s:.1f} s, {dropped} objects stubbed)"
            )
        except Exception as e:  # noqa: BLE001
            self.saved = f"not written: {type(e).__name__}: {str(e)[:200]}"
            logger.warning(
                "MK_COMPOSE_CACHE b%d: entry %s %s", self.rows, self.name, self.saved
            )
        finally:
            with contextlib.suppress(OSError):
                os.unlink(lock)


def _sidecar(export_folder: str | None, key: str) -> dict | None:
    if not export_folder:
        return None
    from vllm_torchtpu.runner import mk_export

    raw = mk_export._read(f"{export_folder.rstrip('/')}/{key}.json")
    return None if raw is None else json.loads(raw)


def _refusal(rec: dict, expect: str | None, export_folder: str | None) -> str | None:
    """Why a found entry is not taken, or None."""
    for path, sha in (rec.get("reads") or {}).items():
        now = _sha_file(path)
        if now != sha:
            return f"the compose read {path}, which {'changed' if now else 'is gone'}"
    read = rec.get("env_read") or {}
    now = mk_envs.word_values(sorted(read))
    for k, v in read.items():
        if now[k] != v:
            return f"the compose read {k}={v!r}, now {now[k]!r}"
    key = rec.get("export_key")
    if expect is not None and key != expect:
        return f"its export key {key} is not TPU_MK_CUT_EXPECT_KEY's {expect}"
    side = _sidecar(export_folder, key) if key else None
    if side is None:
        return f"its export key {key} is not stored in {export_folder}"
    if rec.get("side_off") and side.get("side_effects") != "checked":
        return f"its export {key} is stored without the side effects check"
    return None


def _nearest(folder: str, ident: dict) -> str:
    """The first field an entry of this config written under another name
    differs in, or that there is none."""
    try:
        recs = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".json") and not f.endswith(".tmp")
        ]
    except OSError:
        recs = []
    if not recs:
        return "no entry of this config"
    newest = max(recs, key=os.path.getmtime)
    try:
        with open(newest) as f:
            other = json.load(f).get("identity") or {}
    except (OSError, ValueError):
        return f"its entry {os.path.basename(newest)} is unreadable"
    d = first_difference(other, ident)
    return f"entry {os.path.basename(newest)[:-5]} differs in {d}"


def compose(
    builder: Any,
    cfg: dict,
    *,
    root: str,
    rows: int,
    ranks: int,
    writer: str,
    export_folder: str | None,
    expect: str | None,
    folder: str | None = None,
) -> tuple[Any, Composed]:
    """(the CutServe, the compose's record): loaded from this config's entry
    where one is taken, else `builder()` (the compose) with its reads
    recorded for `Composed.save`."""
    t0 = time.monotonic()
    ident = identity(cfg, root, ranks, writer)
    name = _name(ident)
    if folder is None:
        top = cache_root()
        folder = (
            os.path.join(top, FOLDER, f"r{int(rows)}-{_name(cfg, 12)}") if top else ""
        )
    got = Composed(rows=int(rows), folder=folder, name=name, ident=ident)
    base = os.path.join(folder, name)
    why = None
    rec = None
    if not folder:
        why = "no VLLM_CACHE_ROOT (vllm.envs is not there)"
    else:
        try:
            with open(base + ".json") as f:
                rec = json.load(f)
        except FileNotFoundError:
            why = _nearest(folder, ident)
        except (OSError, ValueError) as e:
            why = f"its record is unreadable ({type(e).__name__})"
    if rec is not None:
        why = _refusal(rec, expect, export_folder)
    if why is None:
        assert rec is not None
        try:
            with open(base + ".pkl", "rb") as f:
                blob = f.read()
            if len(blob) != rec["bytes"] or (
                hashlib.sha256(blob).hexdigest() != rec["sha256"]
            ):
                why = (
                    f"its pickle holds {len(blob)} bytes, not the record's whole "
                    f"{rec['bytes']}"
                )
            else:
                sv = pickle.loads(blob)
                got.source, got.entry_bytes = "cached", len(blob)
                got.seconds = time.monotonic() - t0
                return sv, got
        except Exception as e:  # noqa: BLE001
            why = f"its pickle does not load ({type(e).__name__}: {str(e)[:120]})"
    got.why = why or ""
    t1 = time.monotonic()
    with _Reads() as reads:
        sv = builder()
    got.seconds = time.monotonic() - t1
    got.attrs = dict(vars(sv))
    got.reads = {p: _sha_file(p) for p in reads.inputs() if _outside(p, root)}
    got.env_read = {
        k: v
        for k, v in sorted(reads.env.items())
        if k not in ENV_PLACES and not k.startswith(ENV_PREFIXES)
    }
    try:
        got.side_off = not sv.db.program.side_effects
    except AttributeError:
        got.side_off = None
    return sv, got
