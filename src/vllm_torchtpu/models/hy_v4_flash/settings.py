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
"""Hy4-Flash's settings, from ``additional_config["hy4_flash"]``.

    --additional-config '{"hy4_flash": {"profile": "agent"}}'

Every key is optional:

- ``profile``: ``"chat"`` or ``"agent"``, a row of `PROFILES`. Without it the
  model runs the ``"base"`` row.
- ``dfly_memory``: true adds the drafter's token memory
  (`Settings.dfly_memory`), which needs a profile, and lets
  ``num_speculative_tokens`` go past `MAX_DRAFTER_DRAFTS` (`drafter_drafts`).
- ``dfly_weights``: a safetensors file of DFly tensors (`Settings.dfly_weights`).
- ``dfly_dump``: a path prefix for the drafter's slot states
  (`Settings.dfly_dump`).
- ``debug``: an object of escape hatches (`DEBUG_KEYS`), none of which
  changes a default.

The config hook (`entry.TPUHYV4FlashConfig`) calls `resolve`, which writes the
resolved `Settings` under the section's ``resolved`` key. The engine core and
the workers get a copy of the config and read that key (`from_config`), so
every process runs the same values. The runner installs them in its process
(`install`), for the functions that have no config at hand (`active`).

The section stays in the compile cache key, as every ``additional_config``
section that isn't diagnostics-only does: a setting that changes a compiled
program changes the key.

Standard library only at module level: `register()` imports the config hook,
and the hook imports this module, in every process.
"""

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SECTION = "hy4_flash"
# The key of the section that holds the resolved `Settings`.
RESOLVED = "resolved"

# In xprof traces on a v6e, XLA waits for a SparseCore call right after
# starting it unless `LIBTPU_INIT_ARGS` holds this flag. Its name says that
# the latency-hiding scheduler runs again once the SparseCore calls are placed.
SPARSE_CORE_OVERLAP_FLAG = (
    "--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true"
)

# In a `PROFILES` row, a `dsa_kv_shards` of one shard per tensor-parallel
# rank: `build` puts the served TP size in its place.
PER_TP_RANK = -1

# The most drafts the drafter proposes itself (`drafter_drafts`). With its
# bonus token they fill the 8 rows a verify window takes in an IndexPool
# selection block (`models/hy_v4_flash/kernels/indexpool.py` `window_rows`), and the
# token memory's 13-draft windows were measured with the drafter at this
# count. The checkpoint trains `dfly_block_size - 1` drafts; the drafter's
# later mask slots extend its block up to here (`dfly_config.py`).
MAX_DRAFTER_DRAFTS = 7


@dataclasses.dataclass(frozen=True)
class Settings:
    """What a Hy4-Flash server runs, the same in every process."""

    # In steps of 512 tokens or more, each TP rank keeps the iHC residual
    # streams of its own tokens: block outputs are reduce-scattered instead
    # of all-reduced, and each iHC mix's output is all-gathered
    # (`sequence_parallel.py`).
    sequence_parallel: bool
    # With `sequence_parallel`, MoE layers gather and reduce-scatter the
    # routed experts' latent rows (1,536 lanes) instead of the hidden ones in
    # steps of 1,024 tokens or more, and run the shared expert on each rank's
    # rows; every rank keeps the shared experts' full weights (1.1 GiB, about
    # 14 % of the KV cache). False keeps that memory for KV.
    sp_latent_moe: bool
    # The DFly drafter marks each draft whose survival (its estimated chance
    # of acceptance with every earlier draft's: the product of their softmax
    # probabilities) is below `dfly_skip_below` as skipped: the target's MoE
    # routes it nowhere and the sampler verifies no draft from there on
    # (`dfly_route.py`). Needs `dfly_int8_head`.
    dfly_skip_drafts: bool
    # The survival `dfly_skip_drafts` skips below; 0 adapts it to each step's
    # requests and expected tokens, and skips nothing in steps of more verify
    # rows than the MoE kernel runs densely (`dfly_route.route`). A device
    # value: it compiles nothing.
    dfly_skip_below: float
    # With `dfly_skip_drafts`, a step of one greedy request also verifies a
    # second path in its token bucket's spare rows: the drafter's branch at
    # the depth where its runner-up is likeliest to take over (`tree.py`).
    dfly_tree: bool
    # The longest context (tokens) at which a request drafts and verifies a
    # second path; past it, its steps run without one. 0: no limit. It picks
    # which of the draft bucket's two programs a step runs; both compile.
    dfly_tree_max_context: int
    # With `dfly_skip_drafts`, a device memory of each request's tokens
    # proposes the continuation of the longest earlier match of its last
    # tokens, and a step verifies it wherever it is expected to outlast the
    # drafter's drafts (`dfly_memory.py`). The drafter then proposes at most
    # `MAX_DRAFTER_DRAFTS` of a verify window's drafts and the memory may
    # fill the rest (`drafter_drafts`).
    dfly_memory: bool
    # With `dfly_memory`, search the token memory on the SparseCores
    # (`models/hy_v4_flash/kernels/token_memory_sc.py`) while the TensorCore
    # computes the drafter's forward, where the chip has them; else on the
    # TensorCore.
    dfly_memory_sc: bool
    # The sliding-window layers keep only their window in the KV cache: the
    # runner declares them vLLM sliding-window MLA groups, so their blocks
    # before the window go back to the pool and the DSA layers' blocks hold
    # the context. About 3.2 times the tokens at long contexts. Not with
    # `dfly_tree`.
    window_kv: bool
    # The TP ranks that split each DSA layer's KV cache by token (0 or 1:
    # every rank keeps all of it): position `p` is on rank `p // 128 % n`, a
    # rank attends every query over its keys, and the ranks merge by the
    # log-sum-exp. Each rank holds a 1/n share, so the cache holds n times
    # the tokens of its DSA layers. Needs `window_kv`; the window layers then
    # take 128-token blocks. n is the TP size.
    dsa_kv_shards: int
    # Past about 125k tokens of max context (where two rows of keys per
    # vector subcore don't fit), the SparseCores still select their share of
    # the IndexPool blocks, holding one row of keys at a time.
    indexpool_sc_single_buffer: bool
    # Pages of a request's IndexPool that a verify block fetches and scores
    # per loop step (`models/hy_v4_flash/kernels/indexpool.py` `select_groups`
    # `verify_pages`): the same scores in fewer steps.
    indexpool_verify_pages: int
    # With `sequence_parallel`, in a step whose longest verify window reaches
    # this many positions, each rank selects the IndexPool groups of the
    # verify windows in its own rows only (on the TensorCore), and the ranks
    # gather them, as for long prefills (0: every rank selects every window,
    # part on the SparseCores).
    indexpool_split_verify: int
    # Keep the IndexPool's pooled keys as their e4m3 bytes and a power-of-two
    # scale per key, and its rings in bf16: the same keys and selections in
    # 40 of the 72 KiB a block and DSA layer take, so more KV blocks fit.
    indexpool_fp8: bool
    # With `dsa_kv_shards`, for the DFly drafter's DSA layers: rows a block
    # of compacted attention (0 for none). In a step that compacts, the
    # SparseCores copy each draft block's selected groups of the rank's share
    # to compact pages, and the block attends over those
    # (`dsa_compact_sc.compact_prefill_blocks`), when the pages fit.
    # Compaction sums the same terms in another order, so it changes the
    # drafter's outputs in the last bits. The target's layers don't compact.
    dfly_shard_compact: int
    # With `dfly_shard_compact`: the positions a step's longest request must
    # reach for the step to compact (0: never).
    dfly_shard_compact_windows: int
    # Sixteenths of a prefill's IndexPool selection blocks that the
    # SparseCores select while the TensorCore makes the rest
    # (`models/hy_v4_flash/kernels/indexpool.py` `select_groups`). 0 without
    # `sparse_core_overlap`: the selection stays on the TensorCore.
    indexpool_sc_share: int
    # Runs (1 or 2) in which the SparseCores copy the DSA verify windows'
    # selected KV groups into compact pages for the verify call
    # (`models/hy_v4_flash/kernels/dsa_compact_sc.py`), on the steps where that
    # saves TensorCore time; with 2 a second run's copies overlap the first's
    # attention, so at most 1 without `sparse_core_overlap`. 0: the windows
    # stream every KV block of their context.
    dsa_sc_compact: int
    # The fewest scheduled tokens (the program's padded count) of a program
    # whose DSA layers compact verify windows (`dsa_sc_compact`). The
    # 16-token programs serve one or two requests. On a v6e-8, compacting
    # them tied at 1k and 8k contexts and sped up 80k-token turns by 19 % per
    # user. With `dfly_tree` it is 32: the second path's 16-token programs
    # must not compact (`tree.check_compaction`).
    dsa_sc_compact_min_tokens: int
    # The DFly drafter's greedy lm_head passes read an int8 copy of the
    # lm_head shard (`kernels/int8_top_tokens.py`): half the bytes of bf16.
    # Drafts only; the target verifies them with its bf16 lm_head.
    dfly_int8_head: bool
    # With `dsa_kv_shards`: in a step whose prefill reaches 8,192 positions,
    # each block of prefill rows reads only the 128-position pages of the
    # rank's share that its rows select.
    dsa_shard_skip: bool
    # The drafts of plain-temperature requests are verified from the
    # lm_head's vocab shards (`vocab_verify.py`) instead of all-gathering
    # each verify chunk's logits for the rejection sampler.
    vocab_parallel_verify: bool
    # Whether the served `LIBTPU_INIT_ARGS` hold `SPARSE_CORE_OVERLAP_FLAG`,
    # with which SparseCore calls overlap the TensorCore in xprof traces on a
    # v6e. With it, prefill chunks copy their Engram tiles on the SparseCores
    # (`engram.py`). Without it, measured on a v6e, those copies took as long
    # as the TensorCore's, and the program also loaded the SparseCore's code.
    sparse_core_overlap: bool = True
    # A safetensors file of DFly tensors, in the checkpoint's names, that
    # load in place of the checkpoint's of those names (for example a hidden
    # correction retrained on the drafter's own slot states). "" for none.
    dfly_weights: str = ""
    # With `dfly_skip_drafts`, a path prefix: tensor-parallel rank 0 appends
    # each drafted row's slot states (PREFIX.bin, bf16 [slots, hidden]) and
    # its request id, anchor position, bonus token and drafts (PREFIX.idx).
    # Each step then waits for the copy to the host. "" for none.
    dfly_dump: str = ""


_BASE = Settings(
    sequence_parallel=False,
    sp_latent_moe=True,
    dfly_skip_drafts=False,
    dfly_skip_below=0.15,
    dfly_tree=False,
    dfly_tree_max_context=0,
    dfly_memory=False,
    dfly_memory_sc=True,
    window_kv=False,
    dsa_kv_shards=0,
    indexpool_sc_single_buffer=False,
    indexpool_verify_pages=1,
    indexpool_split_verify=0,
    indexpool_fp8=False,
    dfly_shard_compact=0,
    dfly_shard_compact_windows=0,
    indexpool_sc_share=10,
    dsa_sc_compact=2,
    dsa_sc_compact_min_tokens=16,
    dfly_int8_head=True,
    dsa_shard_skip=True,
    vocab_parallel_verify=True,
)

# The tuned settings, as served with `SPARSE_CORE_OVERLAP_FLAG`. "base" runs
# without a `profile`. "chat" and "agent" both skip unlikely drafts with the
# adaptive threshold and split the iHC streams; "chat" adds the second path
# up to 4,096-token contexts, and "agent" the long-context KV layout (window
# layers keep their window, the DSA layers' cache is split over the TP ranks
# with an FP8 IndexPool).
PROFILES: Mapping[str, Settings] = {
    "base": _BASE,
    "chat": dataclasses.replace(
        _BASE,
        sequence_parallel=True,
        dfly_skip_drafts=True,
        dfly_skip_below=0.0,
        dfly_tree=True,
        dfly_tree_max_context=4096,
        dsa_sc_compact_min_tokens=32,
    ),
    "agent": dataclasses.replace(
        _BASE,
        sequence_parallel=True,
        dfly_skip_drafts=True,
        dfly_skip_below=0.0,
        window_kv=True,
        dsa_kv_shards=PER_TP_RANK,
        indexpool_sc_single_buffer=True,
        indexpool_verify_pages=4,
        indexpool_split_verify=16384,
        indexpool_fp8=True,
        dfly_shard_compact=16,
        dfly_shard_compact_windows=16384,
    ),
}
# The profiles a user may name; "base" is the absence of one.
USER_PROFILES = ("chat", "agent")

# The settings `debug` may set, with their types. Each but the
# `PROFILE_DEBUG_KEYS` has one value in every profile, so setting one changes
# no default.
DEBUG_KEYS: Mapping[str, type] = {
    "dfly_int8_head": bool,
    "dsa_shard_skip": bool,
    "vocab_parallel_verify": bool,
    "sp_latent_moe": bool,
    "dsa_sc_compact": int,
    "dfly_memory_sc": bool,
    "dfly_tree": bool,
    "sequence_parallel": bool,
}
# The `debug` settings that take the place of the profile's value, before
# `check` runs: a chat-profile server at a 131,072-token context turns the
# second path off, and a server can run a profile without sequence
# parallelism.
PROFILE_DEBUG_KEYS = ("dfly_tree", "sequence_parallel")
_USER_KEYS = ("debug", "dfly_dump", "dfly_memory", "dfly_weights", "profile")
_MAX_DSA_SC_COMPACT = 2

_active: Settings | None = None


def _typed(where: str, value: Any, want: type) -> Any:
    """`value` if its type is `want` itself (`1` isn't a bool, nor `True` an
    int); an int is taken for a float."""
    if want is float and type(value) is int:
        return float(value)
    if type(value) is not want:
        raise ValueError(
            f"additional_config.{SECTION}.{where} must be a {want.__name__}, "
            f"got {value!r}"
        )
    return value


def _checked_keys(where: str, raw: Any, valid: tuple[str, ...]) -> dict[str, Any]:
    """`raw` as a dict whose keys are all in `valid`."""
    if not isinstance(raw, dict):
        raise ValueError(
            f"additional_config.{where} must be a JSON object, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - set(valid))
    if unknown:
        raise ValueError(
            f"additional_config.{where} has unknown keys {unknown}; "
            f"valid keys: {sorted(valid)}"
        )
    return raw


def _check_ranges(settings: Settings) -> None:
    for field in dataclasses.fields(Settings):
        value = getattr(settings, field.name)
        if field.type in (int, float) and value < 0:
            raise ValueError(
                f"additional_config.{SECTION}: {field.name} must not be "
                f"negative, got {value!r}"
            )
    if settings.dsa_sc_compact > _MAX_DSA_SC_COMPACT:
        raise ValueError(
            f"additional_config.{SECTION}: dsa_sc_compact must be 0, 1 or 2, "
            f"got {settings.dsa_sc_compact!r}"
        )


def check(settings: Settings, tp_size: int) -> None:
    """Refuse the combinations that the model doesn't run."""
    if settings.dfly_tree and not settings.dfly_skip_drafts:
        raise NotImplementedError(
            "Hy4-Flash: dfly_tree cuts second paths by their survival, so it "
            "needs dfly_skip_drafts"
        )
    if settings.dfly_memory and not settings.dfly_skip_drafts:
        raise NotImplementedError(
            "Hy4-Flash: dfly_memory routes drafts by their survival, so it "
            f"needs dfly_skip_drafts: set {SECTION}.profile to one of "
            f"{list(USER_PROFILES)}"
        )
    if settings.dfly_skip_drafts and not settings.dfly_int8_head:
        raise NotImplementedError(
            "Hy4-Flash: dfly_skip_drafts reads the int8 head's probabilities, "
            f"so it needs dfly_int8_head: remove {SECTION}.debug.dfly_int8_head"
        )
    if settings.window_kv and settings.dfly_tree:
        raise NotImplementedError(
            "Hy4-Flash: window_kv doesn't run with dfly_tree: the draft tree's "
            "pages assume one block table for every layer"
        )
    shards = settings.dsa_kv_shards
    if shards > 1 and (shards != tp_size or not settings.window_kv):
        raise ValueError(
            "Hy4-Flash: dsa_kv_shards must be the TP size and needs window_kv"
        )


def build(raw: Any, *, tp_size: int, sparse_core_overlap: bool) -> Settings:
    """The settings of the user's section `raw` (None: no section) at this
    TP size, with or without `SPARSE_CORE_OVERLAP_FLAG`.

    Strict: an unknown key, an unknown profile or debug setting, or a value
    whose type isn't the key's (`1` for a bool, say), raises `ValueError`. A
    `resolved` key is the hook's own output and is ignored, so building from
    a resolved section gives the same settings again.
    """
    user = (
        {}
        if raw is None
        else dict(_checked_keys(SECTION, raw, (*_USER_KEYS, RESOLVED)))
    )
    profile = user.get("profile")
    if profile is not None and profile not in USER_PROFILES:
        raise ValueError(
            f"additional_config.{SECTION}.profile must be one of "
            f"{list(USER_PROFILES)}, got {profile!r}"
        )
    changes: dict[str, Any] = {}
    debug = _checked_keys(f"{SECTION}.debug", user.get("debug", {}), tuple(DEBUG_KEYS))
    for name, value in debug.items():
        changes[name] = _typed(f"debug.{name}", value, DEBUG_KEYS[name])
    for name, want in (
        ("dfly_weights", str),
        ("dfly_dump", str),
        ("dfly_memory", bool),
    ):
        if name in user:
            changes[name] = _typed(name, user[name], want)
    settings = dataclasses.replace(PROFILES[profile or "base"], **changes)
    if settings.dsa_kv_shards == PER_TP_RANK:
        settings = dataclasses.replace(settings, dsa_kv_shards=tp_size)
    _check_ranges(settings)
    check(settings, tp_size)
    if sparse_core_overlap:
        return settings
    return dataclasses.replace(
        settings,
        sparse_core_overlap=False,
        indexpool_sc_share=0,
        dsa_sc_compact=min(settings.dsa_sc_compact, 1),
    )


def drafter_drafts(settings: Settings, num_speculative_tokens: int) -> int:
    """How many of the `num_speculative_tokens` drafts of a verify window the
    drafter proposes itself: all of them, or with `dfly_memory` at most
    `MAX_DRAFTER_DRAFTS`, the later ones being the token memory's to fill.

    Raises:
        ValueError: More than `MAX_DRAFTER_DRAFTS` drafts without
            `dfly_memory`.
    """
    if settings.dfly_memory:
        return min(num_speculative_tokens, MAX_DRAFTER_DRAFTS)
    if num_speculative_tokens > MAX_DRAFTER_DRAFTS:
        raise ValueError(
            f"Hy4-Flash: the DFly drafter proposes at most {MAX_DRAFTER_DRAFTS} "
            f"drafts, not num_speculative_tokens={num_speculative_tokens}; the "
            f"token memory fills longer verify windows: set {SECTION}.dfly_memory "
            "to true"
        )
    return num_speculative_tokens


def to_dict(settings: Settings) -> dict[str, Any]:
    """`settings` as the JSON-serializable dict `resolve` writes."""
    return dataclasses.asdict(settings)


def from_dict(resolved: Any) -> Settings:
    """The settings of a `to_dict` dict, as a worker reads them: every field,
    no other key, each of its field's type."""
    fields = {f.name: f.type for f in dataclasses.fields(Settings)}
    where = f"{SECTION}.{RESOLVED}"
    values = _checked_keys(where, resolved, tuple(fields))
    missing = sorted(set(fields) - set(values))
    if missing:
        raise ValueError(f"additional_config.{where} lacks {missing}")
    settings = Settings(
        **{
            name: _typed(f"{RESOLVED}.{name}", values[name], cast(type, want))
            for name, want in fields.items()
        }
    )
    _check_ranges(settings)
    return settings


def resolve(vllm_config: "VllmConfig") -> Settings:
    """Resolve the config's section in place and return its settings.

    The config hook calls this in the process that builds the config. It
    reads the user's keys, the TP size and whether the served
    `LIBTPU_INIT_ARGS` hold `SPARSE_CORE_OVERLAP_FLAG`, and writes the result
    under the section's `resolved` key, next to the user's keys. A second
    call reads the same inputs and writes the same section.
    """
    # Here, not at the top: it imports `envs` and the logger.
    from vllm_torchtpu import env_override

    extra = cast("dict[str, Any]", vllm_config.additional_config)
    raw = extra.get(SECTION)
    settings = build(
        raw,
        tp_size=vllm_config.parallel_config.tensor_parallel_size,
        sparse_core_overlap=SPARSE_CORE_OVERLAP_FLAG
        in env_override.experimental_libtpu_init_args(),
    )
    extra[SECTION] = {**(raw or {}), RESOLVED: to_dict(settings)}
    return settings


def from_config(vllm_config: "VllmConfig") -> Settings:
    """The settings the config hook resolved into `vllm_config`."""
    section = cast("dict[str, Any]", vllm_config.additional_config).get(SECTION)
    if not isinstance(section, dict) or RESOLVED not in section:
        raise ValueError(
            f"additional_config.{SECTION} holds no resolved settings: the "
            "Hy4-Flash config hook (TPUHYV4FlashConfig) didn't run on this config"
        )
    return from_dict(section[RESOLVED])


def install(settings: Settings) -> None:
    """Make `settings` this process's (`active`). The runner installs its
    config's before it builds the model."""
    global _active
    _active = settings


def active() -> Settings:
    """This process's settings, for code with no config at hand."""
    if _active is None:
        raise RuntimeError(
            "Hy4-Flash's settings aren't installed in this process: the runner "
            f"installs additional_config.{SECTION}'s before it builds the model "
            "(settings.install)"
        )
    return _active
