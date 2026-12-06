# SPDX-License-Identifier: Apache-2.0
"""A non-finite value planted on the served path (TPU_MK_PLANT), for the row
quarantine's rehearsals.

At one served step, counted from the plant's bind at the end of the runner's
warmup (step 0 is the first step after it), one request, named by its input
batch index at that step, gets one of two faults:

- entry: its rows of the step's input are non-finite where the step lays
  layer 0's rows. The request's tokens are taken, for that step's forward
  only, as one token id that no other row of the step holds, and that token's
  embedding row, on the rank whose vocabulary shard holds it, is set to the
  value (NaN, +inf, -inf, or 2^65, finite in bf16 and f32 with a square that
  overflows f32) before the forward and put back right after it. The
  embedding's all-reduce adds the other ranks' zeros, so every rank lays the
  value. The megakernel's entry test (mk_tables.entry_quarantine) then sees
  the rows; on a stock step the backbone takes them as laid.
- pool: every byte of one of its blocks' pages is set to 0xFF in the named
  pools of the named decoder layers, before the step's forward, in place,
  and left there. 0xFF is a NaN code in every float form the pools hold
  (e4m3 records, the index keys' UE8M0 scale, bf16 and f32 words). "latent"
  names the MLA pools (nope and rope), "index" the DSA index pool.

Both are device writes the host issues around the step's forward; no compiled
graph changes, and with the switch unset nothing is created. The plant fires
once. Every rank decides alike from the same scheduler output, so the ranks'
collectives stay matched.

Several plants, each at its own step, are joined by ";" (for example one
request at step N and another at N + 1, the stamp's device check); they are
bound together and count the same steps.

Grammar of one plant: "step=<n>,req=<i>,form=entry|pool", then for entry
"value=nan|+inf|-inf|big" (default nan) and for pool
"pools=latent|index|latent+index" (default both), "block=full|<j>" (default
full: the last block the request's computed tokens fill; <j> indexes the
blocks holding its computed tokens, negative from the last), "layers=<a>" or
"layers=<a>-<b>" (the model's layer numbers, both ends included; default
every decoder layer) and "members=<m>[+<m>...]" (DCP members whose pages are
written; default every member).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FORMS = ("entry", "pool")
# 2^65 is exact in bf16; its square, 2^130, overflows f32.
VALUES = {"nan": math.nan, "+inf": math.inf, "-inf": -math.inf, "big": 2.0**65}
# The pools each named kind writes (mk_alternate.LayerPools' names).
KINDS = {"latent": ("nope", "rope"), "index": ("index",)}
_COMMON = ("step", "req", "form")
_KEYS = {
    "entry": frozenset(_COMMON + ("value",)),
    "pool": frozenset(_COMMON + ("pools", "block", "layers", "members")),
}


@dataclasses.dataclass(frozen=True)
class PlantSpec:
    """What TPU_MK_PLANT names (the module docstring's grammar)."""

    step: int
    req: int
    form: str
    value: str = "nan"
    pools: tuple[str, ...] = ("latent", "index")
    block: str | int = "full"
    layers: tuple[int, int] | None = None
    members: tuple[int, ...] | None = None


def _count(key: str, v: str) -> int:
    if not v.isdigit():
        raise ValueError(f"TPU_MK_PLANT {key}={v!r}: need a count (0, 1, ...)")
    return int(v)


def parse(text: str) -> PlantSpec | None:
    """The plant TPU_MK_PLANT names, None when empty; a value outside the
    grammar raises ValueError naming its key."""
    text = text.strip()
    if not text:
        return None
    kv: dict[str, str] = {}
    for item in text.split(","):
        key, eq, v = item.strip().partition("=")
        if not eq or not key:
            raise ValueError(f"TPU_MK_PLANT item {item!r}: need key=value")
        if key in kv:
            raise ValueError(f"TPU_MK_PLANT {key}: given twice")
        kv[key] = v.strip()
    for key in _COMMON:
        if key not in kv:
            raise ValueError(f"TPU_MK_PLANT {text!r}: {key}= is missing")
    form = kv["form"]
    if form not in FORMS:
        raise ValueError(f"TPU_MK_PLANT form={form!r}: one of {list(FORMS)}")
    extra = sorted(set(kv) - _KEYS[form])
    if extra:
        raise ValueError(
            f"TPU_MK_PLANT {extra[0]}=: not a key of form={form} "
            f"(keys {sorted(_KEYS[form])})"
        )
    out: dict[str, Any] = {
        "step": _count("step", kv["step"]),
        "req": _count("req", kv["req"]),
        "form": form,
    }
    if "value" in kv:
        if kv["value"] not in VALUES:
            raise ValueError(
                f"TPU_MK_PLANT value={kv['value']!r}: one of {list(VALUES)}"
            )
        out["value"] = kv["value"]
    if "pools" in kv:
        pools = tuple(kv["pools"].split("+"))
        bad = [p for p in pools if p not in KINDS]
        if bad or len(set(pools)) != len(pools):
            raise ValueError(
                f"TPU_MK_PLANT pools={kv['pools']!r}: '+'-joined, each once, of "
                f"{list(KINDS)}"
            )
        out["pools"] = pools
    if "block" in kv:
        b = kv["block"]
        if b != "full":
            try:
                out["block"] = int(b)
            except ValueError:
                raise ValueError(
                    f"TPU_MK_PLANT block={b!r}: 'full' or a block index"
                ) from None
    if "layers" in kv:
        a, dash, b = kv["layers"].partition("-")
        lo = _count("layers", a)
        hi = _count("layers", b) if dash else lo
        if hi < lo:
            raise ValueError(f"TPU_MK_PLANT layers={kv['layers']!r}: a-b with a <= b")
        out["layers"] = (lo, hi)
    if "members" in kv:
        members = tuple(_count("members", m) for m in kv["members"].split("+"))
        if len(set(members)) != len(members):
            raise ValueError(f"TPU_MK_PLANT members={kv['members']!r}: each once")
        out["members"] = members
    return PlantSpec(**out)


def parse_all(text: str) -> list[PlantSpec]:
    """Every plant TPU_MK_PLANT names (";"-joined, each at its own step), by
    step; empty when unset."""
    if not text.strip():
        return []
    parts = text.split(";")
    if any(not p.strip() for p in parts):
        raise ValueError(f"TPU_MK_PLANT {text!r}: an empty plant between ';'")
    specs = [parse(p) for p in parts]
    out = [sp for sp in specs if sp is not None]
    steps = [sp.step for sp in out]
    if len(set(steps)) != len(steps):
        raise ValueError(
            f"TPU_MK_PLANT {text!r}: two plants at one step ({sorted(steps)})"
        )
    return sorted(out, key=lambda sp: sp.step)


def plant_env_set() -> bool:
    """Whether TPU_MK_PLANT names a plant: a served gate asserts it does not
    on any key of record."""
    return bool(envs.TPU_MK_PLANT.strip())


def maybe_create() -> ServedPlant | PlantSet | None:
    """The plant TPU_MK_PLANT names (a PlantSet for several), or None when it
    is unset. A value outside the grammar stops the start here, before the
    warmup."""
    specs = parse_all(envs.TPU_MK_PLANT)
    if not specs:
        return None
    if len(specs) == 1:
        return ServedPlant(specs[0])
    return PlantSet([ServedPlant(sp) for sp in specs])


def layer_pools(backbone: torch.nn.Module) -> list:
    """Each decoder layer's KV tensors by name, as the adapter's bind reads
    them (MkEngine._bind)."""
    from vllm_torchtpu.runner import mk_alternate as MA
    from vllm_torchtpu.runner import mk_capture

    out = []
    bb = backbone
    for li, layer in enumerate(bb.layers[bb.start_layer : bb.end_layer]):
        pools: dict[str, torch.Tensor] = {}
        for role, m in mk_capture._attn_modules(layer):
            tensors = mk_capture._kv_tensors(m.kv_cache)
            if role == "mla" and len(tensors) >= 2:
                pools["nope"], pools["rope"] = tensors[0], tensors[1]
            elif role != "mla" and tensors:
                pools["index"] = tensors[0]
        out.append(MA.LayerPools(bb.start_layer + li, pools))
    return out


def nan_pages(t: torch.Tensor, ids: list[int]) -> None:
    """Sets every byte of pages `ids` of pool `t` to 0xFF, in place. On a
    device the pages go through the in-place Pallas slot write, padded to 64
    copies as mk_alternate.put_pages pads them, so no pool-sized buffer is
    made."""
    from vllm_torchtpu.runner import mk_alternate as MA

    shape = tuple(t.shape[1:])
    width = shape[-1] * t.element_size()
    one = torch.full((1, *shape[:-1], width), 0xFF, dtype=torch.uint8).view(t.dtype)
    if t.device.type == "cpu":
        idx = torch.tensor(ids, dtype=torch.long)
        MA.storage(t).index_copy_(0, idx, MA.storage(one.expand(len(ids), *shape)))
        return
    from vllm_torchtpu.kernels.partial_kv_update import pallas_index_copy_

    m = max(64, 1 << (len(ids) - 1).bit_length())
    pid = list(ids) + [ids[0]] * (m - len(ids))
    upd = one.expand(m, *shape).contiguous().to(t.device)
    pallas_index_copy_(t, torch.tensor(pid, dtype=torch.int32).to(t.device), upd)


def free_token(others: torch.Tensor, vocab: int) -> int:
    """The largest token id below `vocab` that no entry of `others` holds."""
    seen = torch.zeros(vocab, dtype=torch.bool)
    o = others.reshape(-1).long()
    seen[o[(o >= 0) & (o < vocab)]] = True
    free = torch.nonzero(~seen).reshape(-1)
    if free.numel() == 0:
        raise RuntimeError("TPU_MK_PLANT: every token id is in the step")
    return int(free[-1])


class ServedPlant:
    """The plant of one start (TPU_MK_PLANT): bound once at the end of the
    runner's warmup, consulted at every served step's start (begin_step) and
    around the step's forward (entry)."""

    def __init__(self, spec: PlantSpec) -> None:
        self.spec = spec
        self.bound = False
        # Served steps begun since the bind.
        self.steps = 0
        # What the due step did, or why it did nothing (the MK_PLANT line).
        self.fired: dict[str, Any] | None = None
        self.rank = 0
        self.member = 0
        self.layers: list = []
        self.embed: Any = None
        # The due entry plant's request (input batch index) and step, set at
        # the step's start and taken by its forward.
        self._entry: tuple[int, int] | None = None

    def bind(self, runner: Any) -> None:
        """Reads the backbone's pools and embedding and starts the step count;
        logs the plant at warning level. A plant this model cannot take stops
        the start."""
        from vllm_torchtpu.runner import mk_capture

        sp = self.spec
        bb = mk_capture.find_backbone(runner.model)
        if bb is None:
            raise ValueError(f"TPU_MK_PLANT {sp}: the model has no decoder backbone")
        self.rank = int(getattr(runner, "_profiler_rank", 0))
        self.member = mk_capture._dcp()[0]
        if sp.form == "entry":
            if bb.config.tie_word_embeddings:
                raise ValueError(
                    "TPU_MK_PLANT form=entry: the embedding is tied to the LM "
                    "head, so a planted embedding row would reach every "
                    "request's logits"
                )
            self.embed = bb.embed_tokens
        else:
            self.layers = layer_pools(bb)
            have = [lp.layer for lp in self.layers]
            if sp.layers is not None and not (
                have and have[0] <= sp.layers[0] and sp.layers[1] <= have[-1]
            ):
                raise ValueError(
                    f"TPU_MK_PLANT layers={sp.layers}: the backbone's layers are "
                    f"{have[:1]} to {have[-1:]}"
                )
        self.steps = 0
        self.bound = True
        logger.warning(
            "MK_PLANT armed (rank %d, DCP member %d): %s; served steps count "
            "from here (step 0 is the next one). A served key of record must "
            "not run with TPU_MK_PLANT set.",
            self.rank,
            self.member,
            dataclasses.asdict(sp),
        )

    def begin_step(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        """Counts the step; at the named one, writes the pool plant, or marks
        the entry plant for the step's forward."""
        self._entry = None
        if not self.bound:
            return
        step, self.steps = self.steps, self.steps + 1
        sp = self.spec
        if step != sp.step:
            return
        ib = runner.input_batch
        i = sp.req
        if i >= ib.num_reqs:
            self._skip(step, f"batch index {i} is past the step's {ib.num_reqs}")
            return
        req_id = ib.req_ids[i]
        if req_id not in scheduler_output.num_scheduled_tokens:
            self._skip(step, f"request {req_id} (index {i}) is not scheduled")
            return
        if sp.form == "pool":
            self._pool(runner, step, i, req_id)
        elif num_chunks != 1:
            self._skip(step, f"the step runs {num_chunks} forward chunks")
        else:
            self._entry = (i, step)

    def entry_due(self) -> bool:
        """Whether the next forward takes the entry plant."""
        return self._entry is not None

    def entry(
        self, runner: Any, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, Callable[[], None]]:
        """The step's input ids with the planted request's tokens replaced by
        a token no other row holds, whose embedding row is set to the value on
        the rank holding it; and the call that puts the row back, made right
        after the forward is issued. Reads the step's ids to the host."""
        assert self._entry is not None
        (i, step), self._entry = self._entry, None
        sp = self.spec
        qsl = runner.query_start_loc_np
        a, b = int(qsl[i]), int(qsl[i + 1])
        host = input_ids.to("cpu")
        others = torch.cat([host[:a], host[b:]])
        emb = self.embed
        tok = free_token(others, int(emb.org_vocab_size))
        ids = host.clone()
        ids[a:b] = tok
        lo = int(emb.shard_indices.org_vocab_start_index)
        hi = int(emb.shard_indices.org_vocab_end_index)
        owner = lo <= tok < hi
        undo: Callable[[], None] = _noop
        if owner:
            w = emb.weight
            r = torch.tensor([tok - lo], dtype=torch.long).to(w.device)
            old = w.index_select(0, r)
            row = torch.full((1, w.shape[1]), VALUES[sp.value], dtype=w.dtype)
            _put_row(w, r, row.to(w.device))
            undo = functools.partial(_put_row, w, r, old)
        self._log(
            step,
            req=i,
            req_id=runner.input_batch.req_ids[i],
            form="entry",
            value=sp.value,
            token=tok,
            token_rows=[a, b],
            row_owner=owner,
        )
        return ids.to(input_ids.device), undo

    def _pool(self, runner: Any, step: int, i: int, req_id: str) -> None:
        sp = self.spec
        ib = runner.input_batch
        bt = ib.block_table[0]
        per = bt.block_size * bt.dcp_world_size * bt.pcp_world_size
        computed = int(ib.num_computed_tokens_cpu[i])
        written = -(-computed // per)
        j = computed // per - 1 if sp.block == "full" else int(sp.block)
        if j < 0 and sp.block != "full":
            j += written
        if not 0 <= j < written:
            self._skip(
                step,
                f"block {sp.block} of request {req_id}: its {computed} computed "
                f"tokens fill {computed // per} and touch {written} blocks of "
                f"{per} tokens",
            )
            return
        table = bt.get_numpy_array()
        bid = int(table[i, j])
        sharers = [
            ib.req_ids[k]
            for k in range(ib.num_reqs)
            if k != i and bid in table[k, : int(bt.num_blocks_per_row[k])]
        ]
        if sharers:
            self._skip(
                step, f"block {bid} of request {req_id} is shared with {sharers}"
            )
            return
        write = sp.members is None or self.member in sp.members
        n = 0
        if write:
            for lp in self.layers:
                if sp.layers is not None and not (
                    sp.layers[0] <= lp.layer <= sp.layers[1]
                ):
                    continue
                for kind in sp.pools:
                    for name in KINDS[kind]:
                        t = lp.pools.get(name)
                        if t is not None:
                            nan_pages(t, [bid])
                            n += 1
        self._log(
            step,
            req=i,
            req_id=req_id,
            form="pool",
            pools=list(sp.pools),
            block=j,
            block_id=bid,
            computed_tokens=computed,
            layers=list(sp.layers) if sp.layers is not None else "all",
            member=self.member,
            pools_written=n,
        )

    def _skip(self, step: int, why: str) -> None:
        self._log(step, form=self.spec.form, skipped=why)

    def _log(self, step: int, **rec: Any) -> None:
        self.fired = {"rank": self.rank, "step": step, **rec}
        logger.warning("MK_PLANT %s", json.dumps(self.fired, sort_keys=True))


class PlantSet:
    """Several plants of one start, each at its own step, bound together so
    they count the same steps; the runner calls it as one plant."""

    def __init__(self, plants: list[ServedPlant]) -> None:
        self.plants = plants

    @property
    def fired(self) -> list[dict[str, Any] | None]:
        return [p.fired for p in self.plants]

    def bind(self, runner: Any) -> None:
        for p in self.plants:
            p.bind(runner)

    def begin_step(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        for p in self.plants:
            p.begin_step(runner, scheduler_output, num_chunks)

    def entry_due(self) -> bool:
        return any(p.entry_due() for p in self.plants)

    def entry(
        self, runner: Any, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, Callable[[], None]]:
        (due,) = [p for p in self.plants if p.entry_due()]
        return due.entry(runner, input_ids)


def _noop() -> None:
    return None


def _put_row(w: torch.Tensor, r: torch.Tensor, row: torch.Tensor) -> None:
    with torch.no_grad():
        w.index_copy_(0, r, row)
