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
"""The cut step's compose kept in the compile cache (mk_compose): an entry is
named by everything the compose depends on, loads to the same answers, keeps
no function it cannot name, is taken only where its export is stored and is
the expected key, and a miss says why."""

import json
import os
import types

import numpy as np
import pytest

from vllm_torchtpu.runner import mk_compose as MC


class FakeServe:
    """Stands in for mk_serve.CutServe: tables, a closure, the traced step
    and the builder."""

    def __init__(
        self, scale: int = 1, read: str | None = None, record: str | None = None
    ) -> None:
        if read is not None:
            with open(read) as f:
                self.read_back = f.read()
        if record is not None:
            # (a record the compose writes and reads back: no input of it)
            with open(record, "w") as f:
                f.write("memo")
            with open(record) as f:
                self.memo = f.read()

        def payload_of(self_, x):
            return x

        self.payload = types.MethodType(payload_of, self)
        self.np = np
        self.tabs = {"t0": np.arange(16, dtype=np.int32) * scale}
        self.order = ["a", "b"]
        self.cfg = {"rows": 16}
        offset = scale
        self.closure = lambda x: x + offset
        self.fn = lambda *a: a
        self.prog = object()
        self.db = types.SimpleNamespace(
            program=types.SimpleNamespace(side_effects=False)
        )

    def static_tables(self, rank: int) -> dict:
        return {n: v + rank for n, v in self.tabs.items()}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "mkprog"
    for part, fn in (("bottomup", "a.py"), ("parasim", "b.py"), ("share", "c.json")):
        (root / part).mkdir(parents=True)
        (root / part / fn).write_text(f"# {part}\n")
    (root / "inputs").mkdir()
    (root / "inputs" / "schedule.json").write_text("{}")
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setattr(MC, "cache_root", lambda: str(tmp_path / "cache"))
    for k in list(os.environ):
        if k.startswith(MC.ENV_PREFIXES):
            monkeypatch.delenv(k)
    MC._TREE.clear()
    cfg = {"rows": 16, "schedule": str(root / "inputs" / "schedule.json")}
    return root, store, cfg


def _compose(root, store, cfg, builder=None, expect=None):
    MC._TREE.clear()
    return MC.compose(
        builder or (lambda: FakeServe()),
        cfg,
        root=str(root),
        rows=16,
        ranks=8,
        writer="program",
        export_folder=str(store),
        expect=expect,
    )


def _store(store, key, side_effects="checked"):
    (store / f"{key}.json").write_text(json.dumps({"side_effects": side_effects}))


def test_the_name_changes_with_the_tree_the_config_its_files_and_the_words(
    tree, monkeypatch
):
    root, _store_dir, cfg = tree

    def name(c=cfg):
        MC._TREE.clear()
        return MC._name(MC.identity(c, str(root), 8, "program"))

    base = name()
    assert name() == base
    (root / "bottomup" / "a.py").write_text("# changed\n")
    assert name() != base
    after_code = name()
    (root / "inputs" / "schedule.json").write_text('{"x": 1}')
    assert name() != after_code
    after_input = name()
    assert name(dict(cfg, rows=32)) != after_input
    monkeypatch.setenv("BOTTOMUP_ADMISSION_CHECK", "1")
    assert name() != after_input
    monkeypatch.delenv("BOTTOMUP_ADMISSION_CHECK")
    assert name() == after_input
    assert MC._name(MC.identity(cfg, str(root), 16, "program")) != after_input


def test_an_entry_loads_to_the_same_answers_without_its_functions(tree):
    root, store, cfg = tree
    sv, got = _compose(root, store, cfg)
    assert got.source == "fresh" and got.why == "no entry of this config"
    sv.memo_after_compose = "set by the bind"
    got.save(sv, "k" * 24)
    assert "bytes in" in got.saved
    _store(store, "k" * 24)
    back, again = _compose(
        root, store, cfg, builder=lambda: pytest.fail("composed again")
    )
    assert again.source == "cached" and again.name == got.name
    assert back.order == sv.order
    for r in range(8):
        for n, v in sv.static_tables(r).items():
            assert np.array_equal(back.static_tables(r)[n], v)
    assert back.fn is None and back.prog is None
    assert not hasattr(back, "memo_after_compose")
    with pytest.raises(RuntimeError, match="not kept in the entry"):
        back.closure(1)
    with pytest.raises(RuntimeError, match="not kept in the entry"):
        back.payload(1)
    assert back.np is np


def test_the_builds_export_key_reaches_the_record_from_an_entry_or_not(tree):
    root, store, cfg = tree
    sv, fresh = _compose(root, store, cfg)
    assert fresh.export_key is None
    fresh.save(sv, "c" * 24)
    assert fresh.export_key == "c" * 24 and "bytes in" in fresh.saved
    _store(store, "c" * 24)
    back, cached = _compose(
        root, store, cfg, builder=lambda: pytest.fail("composed again")
    )
    assert cached.source == "cached" and cached.export_key is None
    cached.save(back, "c" * 24)
    assert cached.export_key == "c" * 24 and cached.saved == ""


def test_an_entry_is_not_taken_without_its_stored_export_or_under_another_key(tree):
    root, store, cfg = tree
    sv, got = _compose(root, store, cfg)
    got.save(sv, "a" * 24)
    _sv, miss = _compose(root, store, cfg)
    assert miss.source == "fresh" and "is not stored in" in miss.why
    _store(store, "a" * 24, side_effects="on")
    _sv, miss = _compose(root, store, cfg)
    assert miss.source == "fresh" and "without the side effects check" in miss.why
    _store(store, "a" * 24)
    _sv, miss = _compose(root, store, cfg, expect="b" * 24)
    assert miss.source == "fresh" and "TPU_MK_CUT_EXPECT_KEY" in miss.why
    _sv, hit = _compose(root, store, cfg, expect="a" * 24)
    assert hit.source == "cached"


def test_a_file_the_compose_read_that_changed_is_named(tree, tmp_path):
    root, store, cfg = tree
    side = tmp_path / "dump.txt"
    side.write_text("one")
    sv, got = _compose(root, store, cfg, builder=lambda: FakeServe(read=str(side)))
    assert str(side) in got.reads
    got.save(sv, "c" * 24)
    _store(store, "c" * 24)
    side.write_text("two")
    _sv, miss = _compose(root, store, cfg, builder=lambda: FakeServe(read=str(side)))
    assert miss.source == "fresh" and str(side) in miss.why and "changed" in miss.why


def test_a_miss_names_the_first_field_the_configs_entry_differs_in(tree):
    root, store, cfg = tree
    sv, got = _compose(root, store, cfg)
    got.save(sv, "d" * 24)
    _store(store, "d" * 24)
    (root / "parasim" / "b.py").write_text("# moved\n")
    _sv, miss = _compose(root, store, cfg)
    assert miss.source == "fresh" and miss.name != got.name
    assert f"entry {got.name} differs in tree.parasim" in miss.why


def test_a_host_writes_an_entry_once(tree):
    root, store, cfg = tree
    sv, first = _compose(root, store, cfg)
    _sv2, second = _compose(root, store, cfg)
    first.save(sv, "e" * 24)
    second.save(sv, "e" * 24)
    assert "bytes in" in first.saved and second.saved == "written before"
    lock = os.path.join(first.folder, first.name + ".lock")
    with open(lock, "w"):
        pass
    third = MC.Composed(rows=16, folder=first.folder, name=first.name, ident={})
    third.attrs = dict(vars(sv))
    third.save(sv, "e" * 24)
    assert third.saved == "another rank writes it"


def test_a_truncated_pickle_composes_fresh(tree):
    root, store, cfg = tree
    sv, got = _compose(root, store, cfg)
    got.save(sv, "f" * 24)
    _store(store, "f" * 24)
    pkl = os.path.join(got.folder, got.name + ".pkl")
    with open(pkl, "rb") as f:
        blob = f.read()
    os.unlink(pkl)
    with open(pkl, "wb") as f:
        f.write(blob[:-10])
    _sv, miss = _compose(root, store, cfg)
    assert miss.source == "fresh" and "not the record's whole" in miss.why


def test_without_a_cache_root_it_composes_and_writes_nothing(tree, monkeypatch):
    root, store, cfg = tree
    monkeypatch.setattr(MC, "cache_root", lambda: None)
    sv, got = _compose(root, store, cfg)
    assert got.source == "fresh" and "no VLLM_CACHE_ROOT" in got.why
    got.save(sv, "g" * 24)
    assert got.saved == ""


def test_a_record_the_compose_wrote_and_read_back_is_no_input(tree, tmp_path):
    root, store, cfg = tree
    rec = tmp_path / "records" / "dense-fit.json"
    rec.parent.mkdir()
    sv, got = _compose(root, store, cfg, builder=lambda: FakeServe(record=str(rec)))
    assert str(rec) not in got.reads
    got.save(sv, "h" * 24)
    _store(store, "h" * 24)
    rec.unlink()
    _sv, hit = _compose(root, store, cfg, builder=lambda: FakeServe(record=str(rec)))
    assert hit.source == "cached"
