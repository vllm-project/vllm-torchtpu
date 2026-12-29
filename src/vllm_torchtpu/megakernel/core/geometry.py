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
"""Model-level `FromHF`, `LMHead`, and `ModelGeometry` (GQA/GDN + MoE or dense FFN)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from .decls import REQUIRED, FrozenDict, _resolve_field_spec
from .errors import MegakernelConfigError
from .exec_spec import MAX_BATCH_ROWS, ExecSpec
from .modules.gdn import GDNModule
from .modules.gdn.gate import validate_gdn_gate
from .modules.moe.params import MAX_SEEN_EXPERTS, validate_moe_geometry
from .pool.config import cache_exec, resolved_max_pages_per_seq

_KNOWN_FROM_HF_KEYS = frozenset(
    (
        "hidden",
        "layers",
        "vocab",
        "eps",
        "gdn_l2_eps",
        "gdn_gate",
        "rope_theta",
        "rope_partial",
    )
)


@dataclass(frozen=True)
class LMHead:
    """Declarative model-level LM head specification."""

    prefix: str = "lm_head"
    tied_to: str | None = None


def _rebuild_from_hf(items: tuple[tuple[str, Any], ...]) -> FromHF:
    return FromHF(**dict(items))


def _infer_ep_base_er(E: int, e_slots: int) -> int:
    """Infer primary `E // r` (largest power-of-2 split `<= e_slots`)."""
    r = 1
    while E > 0 and E % (r * 2) == 0 and E // r > e_slots:
        r *= 2
    return E // r


class FromHF:
    """Strict model-level geometry declaration from HuggingFace config fields.

    Each keyword maps a canonical key to an HF field name (`str`), `(field, default)`
    pair, or numeric/bool literal (`int | float | bool`). Bare `str` values are
    always resolved as HF config keys (use `(field, default)` for string defaults
    such as `gdn_gate`).
    """

    __slots__ = ("fields",)
    fields: FrozenDict

    def __init__(self, **fields: Any) -> None:
        if not fields:
            raise MegakernelConfigError("FromHF requires at least one field mapping")
        unknown = sorted(set(fields) - _KNOWN_FROM_HF_KEYS)
        if unknown:
            raise MegakernelConfigError(
                f"FromHF got unknown key(s) {unknown}; "
                f"supported: {sorted(_KNOWN_FROM_HF_KEYS)}"
            )
        for k, v in fields.items():
            if isinstance(v, str):
                if not v.strip():
                    raise MegakernelConfigError(
                        f"FromHF field {k!r} HF key must be a non-empty string, "
                        f"got {v!r}"
                    )
            elif isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
                if not v[0].strip():
                    raise MegakernelConfigError(
                        f"FromHF field {k!r} HF key must be a non-empty string, "
                        f"got {v!r}"
                    )
            elif not isinstance(v, (int, float, bool)):
                raise MegakernelConfigError(
                    f"FromHF field {k!r} must be an HF field name, (field, default), "
                    f"or numeric/bool literal, got {v!r}"
                )
        object.__setattr__(self, "fields", FrozenDict(fields))

    def __setattr__(self, name: str, value: Any) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot delete field {name!r}")

    def __eq__(self, other: object) -> Any:
        if isinstance(other, FromHF):
            return self.fields == other.fields
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.fields)

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.fields.items())
        return f"FromHF({args})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_from_hf, (tuple(self.fields.items()),))

    def resolve(self, hf_config: Any) -> FrozenDict:
        """Resolve all declared fields strictly from `hf_config`.

        Delegates to `_resolve_field_spec` (raises `ValueError` on missing keys,
        matching `ModuleBinding.resolve`).
        """
        return FrozenDict(
            {
                name: _resolve_field_spec(
                    hf_config, name, spec_val, REQUIRED, (), explicit=True
                )
                for name, spec_val in self.fields.items()
            }
        )


@dataclass(frozen=True)
class ModelGeometry:
    """Resolved attention / linear-attention (`GQA` + `GDN`) + FFN geometry.

    `E == 0` means no `MoE` (`TOPK`, `I`, `IS` unused); `FF` is the dense FFN
    intermediate size (0: no `DenseMLP`).
    """

    L: int
    att_every: int
    H: int
    NH: int
    NKV: int
    HD: int
    ROT: int
    KH: int
    VH: int
    KD: int
    VD: int
    E: int
    TOPK: int
    I: int  # noqa: E741
    IS: int
    FF: int = 0
    moe_tp: bool = True
    e_slots: int = 0
    eps: float = 1e-6
    gdn_l2_eps: float = 1e-6
    theta: float = 10_000.0
    zero_centered_norm: bool = False
    gdn_gate: str = "silu"

    def nh(self, R: int) -> int:
        return self.NH // R

    def G(self, R: int) -> int:
        return R // self.NKV

    def kh(self, R: int) -> int:
        return GDNModule.lin_in_layout(self, R).kh

    def vh(self, R: int) -> int:
        return GDNModule.lin_in_layout(self, R).vh

    def QKV(self, R: int) -> int:
        return GDNModule.lin_in_layout(self, R).QKV

    def Z(self, R: int) -> int:
        return GDNModule.lin_in_layout(self, R).Z

    def BA(self, R: int) -> int:
        return GDNModule.lin_in_layout(self, R).BA

    def NLI(self, R: int) -> int:
        return GDNModule.lin_in_layout(self, R).NLI

    def NAI(self, R: int) -> int:
        return (2 * self.nh(R) + 2) * self.HD

    def ER(self, R: int) -> int:
        return self.E // R

    def ISR(self, R: int) -> int:
        return self.IS // R

    def IR(self, R: int) -> int:
        return self.I // R if self.moe_tp else self.I

    def FFR(self, R: int) -> int:
        return self.FF // R

    def EW(self, R: int) -> int:
        return (
            self.e_slots
            if self.e_slots > 0
            else (self.E if self.moe_tp else self.ER(R))
        )

    @property
    def NGDN(self) -> int:
        return self.L - self.L // self.att_every

    @property
    def NATT(self) -> int:
        return self.L // self.att_every

    def check(self, ex: ExecSpec) -> None:
        R, B, T, M = ex.R, ex.B, ex.T, ex.M
        for cond, msg in (
            (
                self.att_every >= 1 and self.L >= 1 and self.L % self.att_every == 0,
                f"L={self.L} must be divisible by att_every={self.att_every}",
            ),
            (
                0 < self.ROT <= self.HD
                and self.ROT % 2 == 0
                and R >= 1
                and (R & (R - 1) == 0),
                f"ROT={self.ROT} must be a positive even integer <= HD ({self.HD}) "
                f"and R={R} a power of 2",
            ),
            (
                self.NH >= 1
                and self.NKV >= 1
                and self.NH % R == 0
                and R % self.NKV == 0,
                f"NH={self.NH} and NKV={self.NKV} incompatible with R={R}",
            ),
            (
                1 <= B <= M <= MAX_BATCH_ROWS,
                f"Invalid B={B}, M={M} (expected 1 <= B <= M <= {MAX_BATCH_ROWS})",
            ),
            (T >= 1 and B % T == 0, f"Invalid B={B}, T={T}"),
        ):
            if not cond:
                raise MegakernelConfigError(msg)
        isr = ir = 0
        if self.E:  # `E == 0`: a dense FFN, no MoE
            _, isr, ir, _ = validate_moe_geometry(
                E=self.E,
                R=R,
                TOPK=self.TOPK,
                IS=self.IS,
                I=self.I,
                moe_tp=self.moe_tp,
                e_slots=self.e_slots,
            )
        if not (
            (self.E == 0 or (self.E % 128 == 0 and self.E <= MAX_SEEN_EXPERTS))
            and self.nh(R) <= 8
        ):
            raise MegakernelConfigError(f"Invalid E={self.E}, nh={self.nh(R)}")
        cx = cache_exec(ex)
        if cx.paged_kv:
            if not (
                cx.page_size > 0
                and cx.page_size % 128 == 0
                and ex.ctx > 0
                and ex.ctx % cx.page_size == 0
                and cx.num_pages >= 1
                and resolved_max_pages_per_seq(ex) >= ex.ctx // cx.page_size
            ):
                max_p = resolved_max_pages_per_seq(ex) if cx.page_size > 0 else None
                raise MegakernelConfigError(
                    f"Invalid paged_kv config: page_size={cx.page_size}, "
                    f"ctx={ex.ctx}, num_pages={cx.num_pages}, max_pages={max_p}"
                )
        elif ex.ctx <= 0:
            raise MegakernelConfigError(f"Invalid ctx={ex.ctx} (expected ctx > 0)")
        ffn_dims = (("IR", ir), ("ISR", isr)) if self.E else ()
        if self.FF:
            ffn_dims += (("FFR", self.FFR(R)),)
        for dim_name, n in (("H", self.H), ("HD", self.HD), *ffn_dims):
            if n <= 0 or n % 128 != 0:
                raise MegakernelConfigError(
                    f"Dimension {dim_name}={n} must be a positive multiple of 128"
                )
        if self.NGDN > 0:
            validate_gdn_gate(self.gdn_gate, MegakernelConfigError)
            if not (
                self.KH > 0
                and self.VH > 0
                and self.KH % R == 0
                and self.VH % R == 0
                and self.VH % self.KH == 0
            ):
                raise MegakernelConfigError(
                    f"Invalid GDN heads KH={self.KH}, VH={self.VH}, R={R}"
                )
            lay = GDNModule.lin_in_layout(self, R)
            if lay.vh > 64:
                raise MegakernelConfigError(f"GDN vh={lay.vh} exceeds 64")
            for dim_name, n in (
                ("KD", lay.KD),
                ("VD", lay.VD),
                ("QKV", lay.QKV),
                ("Z", lay.Z),
            ):
                if n <= 0 or n % 128 != 0:
                    raise MegakernelConfigError(
                        f"GDN dimension {n} must be a positive "
                        f"multiple of 128 ({dim_name})"
                    )

    def shrink(
        self, *, periods: int = 2, R: int = 8, ex: ExecSpec | None = None
    ) -> ModelGeometry:
        """Return a tiny geometry (`periods` cycles, legal heads/experts for `R`)."""
        if ex is not None:
            R = ex.R
        if not isinstance(periods, int) or isinstance(periods, bool) or periods < 1:
            raise MegakernelConfigError(f"shrink periods must be >= 1, got {periods!r}")
        if (
            not isinstance(R, int)
            or isinstance(R, bool)
            or R < 1
            or (R & (R - 1)) != 0
            or R > 8
        ):
            raise MegakernelConfigError(
                f"shrink R must be a power of 2 in 1..8, got {R!r}"
            )
        nkv = min(self.NKV, R, 2)
        while R % nkv != 0 and nkv > 1:
            nkv -= 1
        nh = min(self.NH, max(R, nkv, 8))
        if nh % R != 0 or nh % nkv != 0:
            nh = max(R, nkv)
        if nh // R > 8:
            nh = 8 * R
        if self.NGDN > 0:
            kh = min(self.KH, max(R, 8))
            if kh % R != 0:
                kh = R
            vh = kh * min(max(1, self.VH // max(1, self.KH)), 2)
        else:
            kh = vh = 0
        e_tiny = min(self.E, 128)
        if self.e_slots == 0:
            e_slots = 0
        elif self.moe_tp:
            e_slots = e_tiny
        else:
            base_er = _infer_ep_base_er(self.E, self.e_slots)
            extra = min(max(0, self.e_slots - base_er), e_tiny - e_tiny // R)
            e_slots = e_tiny // R + extra
        i_min = 128 * R if self.moe_tp else 128
        is_min = 128 * R
        shrunk = dataclasses.replace(
            self,
            L=periods * self.att_every,
            H=min(self.H, 1024),
            NH=nh,
            NKV=nkv,
            KH=kh,
            VH=vh,
            E=e_tiny,
            TOPK=min(self.TOPK, 4),
            I=max(i_min, min(self.I, 512) // i_min * i_min) if self.E else 0,
            IS=max(is_min, min(self.IS, 512) // is_min * is_min) if self.E else 0,
            FF=max(128 * R, min(self.FF, 512) // (128 * R) * (128 * R))
            if self.FF
            else 0,
            e_slots=e_slots,
        )
        # Preserve non-field metadata attached by callers (e.g. model owner class);
        # never store geometry-derived caches in instance `__dict__`.
        for k, v in vars(self).items():
            if k not in shrunk.__dict__:
                object.__setattr__(shrunk, k, v)
        return shrunk


__all__ = ["FromHF", "LMHead", "ModelGeometry"]
