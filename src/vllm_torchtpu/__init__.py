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
"""Form gate for the shared q38-best-per-band branch (q38 MERGE-LEAD, 2026-11-19).

The package carries two complete forms of the plugin and picks one per process,
once, when ``vllm_torchtpu`` is first imported, from ``Q38_OXPD_FORM``:

* unset or ``0`` (the default): Benliang Wang's form. Its original ``__init__``
  body is stored byte for byte in ``_bl_init.py`` and executes here, in this
  module's namespace; every submodule loads from this directory as before.
* ``1``: the q38 oxpd form, ``_forms/oxpd/vllm_torchtpu/``. Until
  caojx/qwen38-flash-1125-2 this was the ``src/vllm_torchtpu`` tree of q38 commit
  2bc75911f5 ("w3") byte for byte; 1125-2 (54e26bac92) ported 36 files of
  shagarw/q38f-1124-opt into it, so it now equals the ``q38f`` package of 7af8e6ca0b.
  The w3 package itself is kept byte for byte as the named form ``w3`` (below).
  The package ``__path__`` is pointed there, so every ``vllm_torchtpu.*``
  submodule loads from it, and that tree's ``__init__`` executes here. The
  extra ``_forms/oxpd/`` level keeps w3's own path logic exact: its
  tpu_compiler hashes kernel sources relative to ``Path(__file__).parents[2]``,
  which is ``_forms/oxpd/`` here and ``src/`` in a w3 checkout.

Any other value is refused. Nothing from ``_forms/`` is imported when the gate
is unset, and nothing from this directory except this file runs when it is set.
The two forms cannot be mixed in one process.

Named q38 forms (q38 MERGE-1124, 2026-11-24), from ``Q38_FORM``: unset or empty
changes nothing above. ``Q38_FORM=<name>`` runs ``_forms/<name>/vllm_torchtpu/``
exactly the way ``Q38_OXPD_FORM=1`` runs the oxpd form. Each is the
``vllm_torchtpu`` package of the tree a q38 dash point ran, byte for byte
(``_forms/<name>/__init__.py`` names the commit; the point table is
``q38_bands/merge_1124/README.md``): ``k_cut1``, ``k_pkg``, ``k_sup``, ``oxk``,
``d1121``, ``k_sb11``, ``w3`` (the old ``Q38_OXPD_FORM=1`` package, ``_forms/w3`` =
``_forms/oxpd`` of 892c501154 byte for byte; q38 curve branches, 2026-11-30), ``b1f``, ``b3f`` (the pre-b7261403bd living packages, ``_forms/b1f`` / ``_forms/b3f`` = 99b8276fa8's ``_forms/b1`` / ``_forms/b3``
byte for byte: the dash points that ran them re-run on these names), ``q38fpk`` (``_forms/q38fpk`` = 5626375c76's
``_forms/q38f`` byte for byte: the decode package of the PAIRKV cars), ``q38fx`` (``_forms/q38fx`` = the Exos tree's
``_forms/q38f`` byte for byte: 3b578d14ad's q38f package + the 7 files of the Exos q38fpp1 pre-patch; the Exos FP4
points re-run on it), ``b1h0`` / ``b3fa`` / ``q38fh1`` / ``hixf`` (``_forms/<name>`` = 937074d386's living
``_forms/b1`` / ``_forms/b3`` / ``_forms/q38f`` / ``_forms/hix`` byte for byte, frozen before q38 levers edit the
living forms: the h0, FP4-A / C1 / C2, H1-decode and hix points re-run on these names), ``q38fxp`` (``_forms/q38fxp`` = ``_forms/q38fx`` + the 3 PAIRKV
files of 937074d386's ``_forms/q38f`` (``pd_paired.py``, ``pd_staging.py``, ``pool_layout.py``): the Exos-patched q38f
with paired draft KV, a frozen union of two frozen packages), ``q38fxe`` (``_forms/q38fxe`` = ``_forms/q38fxp`` +
fix E on q38f: the 8 q38f files of fix E's q38f half and P-E2 (producer draft-KV cache, flag
``QWEN4_EXP_PD_DRAFT_CACHE``, default off), the Exos and E hunks of ``tpu_connector.py`` merged), ``b3fe`` (``_forms/b3fe`` = ``_forms/b3f`` + fix E's
producer half: the 11 b3 files of the E b3 diff (producer draft-KV cache and its loggers, flag
``QWEN4_EXP_PD_DRAFT_CACHE``, default off), = P-E4's ``_forms/b3`` tree e882ccaf73 byte for byte), ``hixs`` (``_forms/hixs`` = ``_forms/hixf`` with the 7
files of the Exos pre-patch (EXOS-FORM-GAP, HIX-BUNDLE-5 j-19bbebf6): the Exos-pre-patched hix package the hix
c28s4 point served, package tree db25de637b), ``hixsd`` (``_forms/hixsd`` = ``_forms/hixs`` with only
``vllm_torchtpu/spec_decode/eagle3.py`` replaced by the DLF draft-only-load-filter version (sha256 d10bf4b1), i.e. the
``_forms/hix`` of the Exos tree tree_494381f2c_pp_dlf_d10bf4b1 (SRC 22fb8059c3)), ``b1hcovl`` (``_forms/b1hcovl`` = the ``_forms/b1`` of 12a56806e4 with
``vllm_torchtpu/envs.py`` and ``vllm_torchtpu/kernels/qwen4_exp/vllm_adapter.py`` replaced and ``vllm_torchtpu/kernels/qwen4_exp/hc_decode_wide_ovl.py`` added,
i.e. the b1 form that the B2-HC point j-69c8de71 / j-6bf11561 served from tree_b1c77stk3_hcovl1 (SRC 8864711a17)), ``b2benl`` (``_forms/b2benl`` = the ``_forms/b1`` of 12a56806e4 with
29 files replaced and 6 files added (the 35 merged b1 files of the BENLPORT tree benltree_m1),
i.e. the b1 form that the B2 point j-cdf28a8b served from benltree_m1 (SRC c0a566843a)), ``b1h0eh`` / ``b1feh`` (``_forms/b1h0eh`` = ``_forms/b1h0`` and
``_forms/b1feh`` = ``_forms/b1f``, each + fix E's b1 half (the 12 b1 files of P-E3 with the P-E3f fast-path gate:
producer draft-KV cache and the decode-side port, flag ``QWEN4_EXP_PD_DRAFT_CACHE``, default off) + FIX-H (4 files: a
failed host-tier load never kills a multi-group engine; fix E's draft window drops alone): the E-on b1 points re-run
on these names), ``b3feh`` / ``q38fxeh`` (``_forms/b3feh`` = ``_forms/b3fe`` + FIX-H in 4 files and
``_forms/q38fxeh`` = ``_forms/q38fxe`` + FIX-H in 3 files: the fix E forms with FIX-H, as new names so ``b3fe`` /
``q38fxe`` stay frozen), ``b3e`` (``_forms/b3e`` = the living ``_forms/b3`` of the pushed fix E commit
143c491595, tree 6d2c773a7f, frozen: the code PAIR3 P j-4f74cc0d served on both legs), ``q38fxpg`` (``_forms/q38fxpg`` = ``_forms/q38fxp`` of commit
737f243e8d (G1CAR + PRECKEY-LOG + HCF8-PACK on the Z2 tree), tree 53cdb4279b, frozen: the code STK64 canonical
j-0b6a6c68 served on both legs), ``hhb`` (``_forms/hhb`` = ``8f648f1ec8:src`` (git tree a81040c440) byte for byte: the hhb package the A3 point j-6b68cdbb served; its own ``__init__`` runs behind this gate, and the copied ``sitecustomize.py`` is never on sys.path); and the LIVING forms ``b1``, ``hix`` and ``b3``, where new q38 levers land env-keyed
and default-off (``_forms/<form>/__init__.py`` names the lineage). ``q38f`` (Phase 3, 2026-11-25) is the oxpd
package of shagarw/q38f-1124-opt 022524d309 (the q38f-1124-final c4-c64 points), byte for byte
(``_forms/q38f/__init__.py``). Any other name is refused, and so is ``Q38_FORM`` together with
``Q38_OXPD_FORM=1``.
"""

import os as _q38_os

_q38_form = _q38_os.environ.get("Q38_OXPD_FORM", "").strip()
if _q38_form not in ("", "0", "1"):
    raise RuntimeError(
        f"Q38_OXPD_FORM must be unset, 0 or 1 (got {_q38_form!r}); refusing to guess a form"
    )
_q38_named = _q38_os.environ.get("Q38_FORM", "").strip()
if _q38_named:
    if _q38_named not in ("k_cut1", "k_pkg", "k_sup", "oxk", "d1121", "k_sb11", "b1", "hix", "b3", "q38f", "w3", "b1f", "b3f", "q38fpk", "q38fx", "b1h0", "b3fa", "q38fh1", "hixf", "q38fxp", "q38fxe", "b3fe", "hixs", "hixsd", "b1hcovl", "b2benl", "b1h0eh", "b1feh", "b3feh", "q38fxeh", "b3e", "q38fxpg", "hhb"):
        raise RuntimeError(
            f"Q38_FORM must be unset or one of k_cut1, k_pkg, k_sup, oxk, d1121, k_sb11, b1, hix, b3, q38f, w3, b1f, b3f, q38fpk, q38fx, b1h0, b3fa, q38fh1, hixf, q38fxp, q38fxe, b3fe, hixs, hixsd, b1hcovl, b2benl, b1h0eh, b1feh, b3feh, q38fxeh, b3e, q38fxpg, hhb (got {_q38_named!r});"
            " refusing to guess a form"
        )
    if _q38_form == "1":
        raise RuntimeError(
            f"Q38_FORM={_q38_named} and Q38_OXPD_FORM=1 select two forms; set only one"
        )
    __path__[:] = [_q38_os.path.join(_q38_os.path.dirname(__file__), "_forms", _q38_named, "vllm_torchtpu")]
    _q38_body = _q38_os.path.join(__path__[0], "__init__.py")
    __file__ = _q38_body
    import sys as _q38_sys

    print(f"q38 form gate: Q38_FORM={_q38_named}, vllm_torchtpu runs the {_q38_named} form from {__path__[0]}",
          file=_q38_sys.stderr, flush=True)
    del _q38_sys
elif _q38_form == "1":
    __path__[:] = [_q38_os.path.join(_q38_os.path.dirname(__file__), "_forms", "oxpd", "vllm_torchtpu")]
    _q38_body = _q38_os.path.join(__path__[0], "__init__.py")
    __file__ = _q38_body
    import sys as _q38_sys

    print(f"q38 form gate: Q38_OXPD_FORM=1, vllm_torchtpu runs the oxpd form from {__path__[0]}",
          file=_q38_sys.stderr, flush=True)
    del _q38_sys
else:
    _q38_body = _q38_os.path.join(_q38_os.path.dirname(__file__), "_bl_init.py")
with open(_q38_body, "rb") as _q38_f:
    _q38_code = compile(_q38_f.read(), _q38_body, "exec")
del _q38_os, _q38_form, _q38_named, _q38_body, _q38_f
exec(_q38_code)
del _q38_code
