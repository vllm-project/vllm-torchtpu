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
"""Peer-rank compilation artifact discovery, claim coordination, and linking."""

from __future__ import annotations

import contextlib
import glob
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# How often a rank looks for the artifact of the rank of its host that compiles
# a bucket. How long it waits is TPU_PRECOMPILE_PEER_WAIT_S (default 600 s):
# an owner that compiles a bucket but cannot save it leaves a marker (below),
# so the wait only runs out for an owner that died, does not exist, or could
# not write the marker either; the rank then compiles the bucket itself, so a
# timeout costs one redundant compile rather than a stalled start.
DEFAULT_PEER_POLL_S = 0.5
# Suffix of the marker a rank leaves at `<key>.<fingerprint>.failed` when it
# compiled a bucket but could not save it (save failed, nothing serializable),
# so the ranks waiting for that artifact stop waiting at once instead of after
# TPU_PRECOMPILE_PEER_WAIT_S. Markers are keyed by fingerprint so a later save
# of another variant colliding on `key` does not clear this variant's marker.
# Under the static scheduler, a marker for another fingerprint sends the waiter
# to the per-subgroup claim.
# Markers older than this process are left over from an earlier run and
# are ignored; one written this run is minutes newer than the process start,
# so clock skew between the host and a shared cache filesystem does not matter.
FAILED_SUFFIX = ".failed"
FP_SUFFIX = ".fp"
PROCESS_START = time.time()

_peer_wait = threading.local()
_pruned_claims_roots: set[str] = set()
_STALE_CLAIM_AGE_S = 86400.0


def _prune_old_claims(claims_root: str) -> None:
    """Best-effort removal of claim directories from runs older than a day."""
    cutoff = time.time() - _STALE_CLAIM_AGE_S
    with contextlib.suppress(OSError):
        for entry in os.scandir(claims_root):
            if entry.is_dir(follow_symlinks=False):
                with contextlib.suppress(OSError):
                    if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                        shutil.rmtree(entry.path, ignore_errors=True)


def _prune_once(claims_root: str) -> None:
    """Prune stale claim runs under `claims_root` at most once per process."""
    if claims_root not in _pruned_claims_roots:
        _pruned_claims_roots.add(claims_root)
        _prune_old_claims(claims_root)


def _try_claim(path: str, owner_dir: str) -> bool | None:
    """Atomically claim `path` for `owner_dir` via O_EXCL.

    Returns True if claimed, False if already claimed by a peer, or None if
    writing the claim failed with OSError.
    """
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode=0o644)
    except FileExistsError:
        return False
    except OSError as e:
        logger.warning_once(
            "[peer_replay] Falling back to rotated precompile: "
            "cannot write claim %s: %s",
            path,
            e,
        )
        return None
    try:
        with os.fdopen(fd, "w") as f:
            f.write(owner_dir)
    except OSError as e:
        logger.warning_once(
            "[peer_replay] Falling back to rotated precompile: "
            "cannot write claim %s: %s",
            path,
            e,
        )
        return None
    return True


def _read_claim_owner(path: str) -> str:
    """Read the claiming rank dir name from `path`, polling briefly for the writer."""
    for _ in range(50):
        try:
            with open(path) as f:
                owner = f.read().strip()
        except OSError:
            owner = ""
        if owner:
            return owner
        time.sleep(0.1)
    return ""


@contextlib.contextmanager
def wait_for_peer_artifact(
    timeout_s: float,
    allowed_dirs: set[str] | None = None,
    run_id: str | None = None,
) -> Iterator[None]:
    """Within this block, `compile` waits up to `timeout_s` for another rank
    of this host to save the bucket, and replays it, before compiling it.

    If `allowed_dirs` is given (e.g. `{"rank_0_1"}`), only artifacts from those
    rank directories are considered. Outside this block, `compile` still
    replays an artifact a peer has already saved, but does not wait for one.
    `run_id` scopes static-scheduler subgroup claims under
    `<cache_hash>/peer_claims/<run_id>/static/`.
    """
    prev_timeout = getattr(_peer_wait, "timeout_s", 0.0)
    prev_allowed = getattr(_peer_wait, "allowed_dirs", None)
    prev_run_id = getattr(_peer_wait, "run_id", None)
    _peer_wait.timeout_s = timeout_s
    _peer_wait.allowed_dirs = allowed_dirs
    _peer_wait.run_id = run_id
    try:
        yield
    finally:
        _peer_wait.timeout_s = prev_timeout
        _peer_wait.allowed_dirs = prev_allowed
        _peer_wait.run_id = prev_run_id


def parse_cache_dir(cache_dir: str | None) -> tuple[str, str, str] | None:
    """Return `(cache_hash_dir, rank_dir, prefix)` for a `rank_<r>_<dp>` dir."""
    if not cache_dir:
        return None
    own = os.path.normpath(cache_dir)
    rank_path, prefix = os.path.split(own)
    rank_dir = os.path.basename(rank_path)
    if re.fullmatch(r"rank_\d+_\d+", rank_dir) is None:
        return None
    return os.path.dirname(rank_path), rank_dir, prefix


def peer_fp_paths(
    cache_dir: str | None,
    key: str,
    fingerprint: str,
    allowed_dirs: set[str] | None = None,
) -> list[str]:
    """Per-rank fingerprint-disambiguated peer-replay hard links.

    vLLM keys `save_path` by `(subgraph, bucket)` without a graph
    fingerprint, so two `shape_variants` traces colliding on the same `key`
    overwrite `<rank>/<prefix>/<key>` and its `.fp` sidecar. Hard-linking
    saved/replayed artifacts into `<rank>/peer_fp/<prefix>/<key>.<fp>`
    (sibling of `<prefix>` so `hash/` and `<rank>/<prefix>/` listings stay
    unchanged) preserves each graph version per rank while honoring
    `allowed_dirs`.
    """
    parsed = parse_cache_dir(cache_dir)
    if parsed is None:
        return []
    cache_hash_dir, _, prefix = parsed
    assert cache_dir is not None
    mine_fp = peer_fp_path(cache_dir, key, fingerprint)
    rel = os.path.join("peer_fp", prefix, f"{key}.{fingerprint}")
    if allowed_dirs is not None:
        raw = [
            os.path.join(cache_hash_dir, rank_dir, rel)
            for rank_dir in sorted(allowed_dirs)
        ]
        cands = [p for p in raw if p != mine_fp and os.path.exists(p)]
    else:
        pattern = os.path.join(
            glob.escape(cache_hash_dir),
            "rank_*_*",
            "peer_fp",
            glob.escape(prefix),
            glob.escape(f"{key}.{fingerprint}"),
        )
        cands = sorted(p for p in glob.glob(pattern) if p != mine_fp)
    return cands


def peer_fp_path(cache_dir: str | None, key: str, fingerprint: str) -> str | None:
    """This rank's `<rank>/peer_fp/<prefix>/<key>.<fingerprint>` path."""
    parsed = parse_cache_dir(cache_dir)
    if parsed is None:
        return None
    cache_hash_dir, rank_dir, prefix = parsed
    return os.path.join(
        cache_hash_dir, rank_dir, "peer_fp", prefix, f"{key}.{fingerprint}"
    )


def link_peer_fp(src: str, dst: str) -> None:
    """Hard-link (or copy across filesystems) an artifact and its `.fp` file."""
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        src_fp = src + FP_SUFFIX
        if os.path.exists(src_fp):
            with contextlib.suppress(FileExistsError):
                os.link(src_fp, dst + FP_SUFFIX)
        with contextlib.suppress(FileExistsError):
            os.link(src, dst)
    except OSError:
        # Cross-filesystem fallback.
        link_artifact(src, dst)


def peer_paths(
    cache_dir: str | None,
    key: str,
    allowed_dirs: set[str] | None = None,
) -> list[str]:
    """Where the other ranks have saved their artifact for `key`.

    vLLM gives each rank its own `<hash>/rank_<rank>_<dp_rank>/<prefix>`
    cache dir, so another rank's artifact for the same bucket sits at the
    same relative path under its `rank_*` dir. Any DP rank counts: the
    owner of a bucket can be in another DP group of the host, and the
    fingerprint check decides whether its artifact fits. Only dirs on this
    host's disk are seen unless the cache root is shared.
    """
    parsed = parse_cache_dir(cache_dir)
    if parsed is None:
        return []
    cache_hash_dir, _, prefix = parsed
    assert cache_dir is not None
    mine = os.path.join(os.path.normpath(cache_dir), key)
    if allowed_dirs is not None:
        return sorted(
            p
            for rank_dir in allowed_dirs
            for p in (os.path.join(cache_hash_dir, rank_dir, prefix, key),)
            if p != mine and os.path.exists(p)
        )
    pattern = os.path.join(
        glob.escape(cache_hash_dir),
        "rank_*_*",
        glob.escape(prefix),
        glob.escape(key),
    )
    return sorted(p for p in glob.glob(pattern) if p != mine)


def failed_marker_path(cache_dir: str, key: str, fingerprint: str) -> str:
    """This rank's `<cache_dir>/<key>.<fingerprint>.failed` marker path."""
    return os.path.join(cache_dir, f"{key}.{fingerprint}{FAILED_SUFFIX}")


def mark_failed(cache_dir: str, key: str, fingerprint: str) -> None:
    """Tell this host's waiting ranks that this rank will not save `(key, fingerprint)`.

    The marker is keyed by and holds `fingerprint`: a waiter with the same
    fingerprint compiles at once, and under the static scheduler a marker with
    another fingerprint sends the waiter to the per-subgroup claim.
    Writing it (not just opening it) also refreshes the mtime
    of a marker left by an earlier run.
    """
    marker = failed_marker_path(cache_dir, key, fingerprint)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(marker, "w") as f:
            f.write(fingerprint)
    except OSError as e:
        logger.warning(
            "[TpuCompilerAdaptor] Could not write %s; ranks waiting for this "
            "range will wait out TPU_PRECOMPILE_PEER_WAIT_S: %s",
            marker,
            e,
        )


def clear_failed(cache_dir: str, key: str, fingerprint: str) -> None:
    """Drop an earlier marker for `(key, fingerprint)`, now that it is saved."""
    with contextlib.suppress(OSError):
        os.remove(failed_marker_path(cache_dir, key, fingerprint))


def peer_failed(
    cache_dir: str | None,
    key: str,
    fingerprint: str | None,
    allowed_dirs: set[str] | None = None,
) -> str | None:
    """A marker another rank left this run for `key`.

    When `fingerprint` is given, matches only markers written for that
    graph; when `None`, matches any marker written this run.
    """
    if fingerprint is not None:
        paths = peer_paths(
            cache_dir,
            f"{key}.{fingerprint}{FAILED_SUFFIX}",
            allowed_dirs=allowed_dirs,
        )
    else:
        parsed = parse_cache_dir(cache_dir)
        if parsed is None:
            return None
        cache_hash_dir, _, prefix = parsed
        assert cache_dir is not None
        own_dir = os.path.normpath(cache_dir)
        filename_pattern = f"{glob.escape(key)}.*{glob.escape(FAILED_SUFFIX)}"
        if allowed_dirs is not None:
            raw: list[str] = []
            for rank_dir in sorted(allowed_dirs):
                pattern = os.path.join(
                    glob.escape(cache_hash_dir),
                    glob.escape(rank_dir),
                    glob.escape(prefix),
                    filename_pattern,
                )
                raw.extend(glob.glob(pattern))
            paths = sorted(
                p for p in raw if os.path.normpath(os.path.dirname(p)) != own_dir
            )
        else:
            pattern = os.path.join(
                glob.escape(cache_hash_dir),
                "rank_*_*",
                glob.escape(prefix),
                filename_pattern,
            )
            paths = sorted(
                p
                for p in glob.glob(pattern)
                if os.path.normpath(os.path.dirname(p)) != own_dir
            )
    for path in paths:
        with contextlib.suppress(OSError):
            if os.path.getmtime(path) < PROCESS_START:
                continue
            if fingerprint is None:
                return path
            with open(path) as f:
                if f.read() == fingerprint:
                    return path
    return None


def peer_fingerprint_matches(path: str, fingerprint: str, *, warn: bool = True) -> bool:
    """Check `<path>.fp` before unpickling to skip mismatched graphs."""
    fp_path = path + FP_SUFFIX
    try:
        with open(fp_path) as f:
            peer_fp = f.read().strip()
    except OSError:
        return False
    if peer_fp == fingerprint:
        return True
    if warn:
        logger.warning(
            "[TpuCompilerAdaptor] Ignoring artifact %s: "
            "built from a different graph (%s vs %s)",
            path,
            peer_fp,
            fingerprint,
        )
    return False


def claim(cache_dir: str, key: str, fingerprint: str, run_id: str | None) -> str:
    """Claim compiling `key` for `fingerprint` in this run's claim directory."""
    mine = os.path.join(cache_dir, key)
    if run_id is None:
        return mine
    parsed = parse_cache_dir(cache_dir)
    if parsed is None:
        return mine
    cache_hash_dir, rank_dir, prefix = parsed
    claims_root = os.path.join(cache_hash_dir, "peer_claims")
    _prune_once(claims_root)
    claim_dir = os.path.join(claims_root, run_id, "static", prefix)
    try:
        os.makedirs(claim_dir, exist_ok=True)
    except OSError as e:
        logger.warning(
            "[TpuCompilerAdaptor] Could not claim %s; compiling it here: %s",
            claim_dir,
            e,
        )
        return mine
    claim_file = os.path.join(claim_dir, f"{key}.{fingerprint}")
    claimed = _try_claim(claim_file, rank_dir)
    if claimed is not False:
        return mine
    owner_dir = _read_claim_owner(claim_file)
    if not owner_dir:
        return mine
    return os.path.join(cache_hash_dir, owner_dir, prefix, key)


def owner_failed(owner: str, fingerprint: str) -> bool:
    """Whether `owner` left a failed marker this run for `fingerprint`."""
    marker = f"{owner}.{fingerprint}{FAILED_SUFFIX}"
    with contextlib.suppress(OSError):
        if os.path.getmtime(marker) >= PROCESS_START:
            with open(marker) as f:
                return f.read() == fingerprint
    return False


def try_replay_paths(
    paths: list[str],
    fingerprint: str,
    replay: Callable[[str], Callable[..., Any] | None],
    seen_inodes: set[tuple[int, int]],
) -> tuple[Callable[..., Any], str] | None:
    """Replay the first matching, unvisited artifact from `paths`."""
    for path in paths:
        if not peer_fingerprint_matches(path, fingerprint):
            continue
        try:
            st = os.stat(path)
            inode = (st.st_dev, st.st_ino)
        except OSError:
            continue
        if inode in seen_inodes:
            continue
        compiled_fn = replay(path)
        if compiled_fn is not None:
            return compiled_fn, path
        seen_inodes.add(inode)
    return None


def replay_from_peer(
    cache_dir: str | None,
    key: str,
    fingerprint: str,
    replay: Callable[[str], Callable[..., Any] | None],
    *,
    poll_s: float | None = None,
) -> tuple[Callable[..., Any], str] | None:
    """Replay the artifact another rank saved for this bucket.

    Waits for one to appear inside `wait_for_peer_artifact`. Returns the
    runnable and the peer's path, or None to compile: nothing appeared in
    time, a rank compiling this graph left a marker saying it will not save
    it, or what appeared was built from a different graph. Under the static
    scheduler (`allowed_dirs is None`), when a waiting rank sees only peer
    artifacts or a failed marker from another subgroup's fingerprint, it
    elects one owner per `(key, fingerprint)` so only one rank of its
    subgroup compiles and the others replay it.
    """
    effective_poll_s = DEFAULT_PEER_POLL_S if poll_s is None else poll_s
    timeout_s = getattr(_peer_wait, "timeout_s", 0.0)
    deadline = time.monotonic() + timeout_s
    allowed = getattr(_peer_wait, "allowed_dirs", None)
    seen_inodes: set[tuple[int, int]] = set()
    peer_failed_other = False

    def _matching_candidates() -> tuple[list[str], list[str]]:
        cur_fp = peer_fp_paths(cache_dir, key, fingerprint, allowed_dirs=allowed)
        cur_paths = peer_paths(cache_dir, key, allowed_dirs=allowed)
        if allowed is not None:
            cur_paths = [
                p
                for p in cur_paths
                if peer_fingerprint_matches(p, fingerprint, warn=False)
            ]
        else:
            # Wait for `.fp` only on paths created or linked during this run
            # (`st_ctime` updates on `os.link`, unlike `st_mtime`); pre-existing
            # paths without `.fp` fall through to `claim` instead of timing out.
            def _ready_or_stale(p: str) -> bool:
                if os.path.exists(p + FP_SUFFIX):
                    return True
                with contextlib.suppress(OSError):
                    return os.stat(p).st_ctime < PROCESS_START
                return False

            cur_paths = [p for p in cur_paths if _ready_or_stale(p)]
        return cur_fp, cur_paths

    fp_paths, paths = _matching_candidates()
    while not fp_paths and not paths and time.monotonic() < deadline:
        failed = peer_failed(cache_dir, key, fingerprint, allowed_dirs=allowed)
        if failed is not None:
            logger.info(
                "[TpuCompilerAdaptor] %s: its owner could not save it; "
                "compiling it here instead of waiting",
                failed,
            )
            return None
        if allowed is None and peer_failed(cache_dir, key, None) is not None:
            peer_failed_other = True
            break
        time.sleep(effective_poll_s)
        fp_paths, paths = _matching_candidates()
    candidates = [*fp_paths, *paths] if fp_paths else paths
    replayed = try_replay_paths(candidates, fingerprint, replay, seen_inodes)
    if (
        replayed is not None
        or allowed is not None
        or (not candidates and not peer_failed_other)
        or timeout_s <= 0.0
    ):
        return replayed

    assert cache_dir is not None
    mine = os.path.join(cache_dir, key)
    run_id = getattr(_peer_wait, "run_id", None)
    owner = claim(cache_dir, key, fingerprint, run_id)
    if owner == mine:
        return None
    owner_fp = peer_fp_path(os.path.dirname(owner), key, fingerprint)

    def _owner_ready() -> bool:
        if owner_fp is not None:
            if os.path.exists(owner_fp):
                return True
            return os.path.exists(owner) and peer_fingerprint_matches(
                owner, fingerprint, warn=False
            )
        return os.path.exists(owner)

    while not _owner_ready():
        if owner_failed(owner, fingerprint):
            logger.info(
                "[TpuCompilerAdaptor] %s: its owner could not save it; "
                "compiling it here instead of waiting",
                owner,
            )
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(effective_poll_s)
    owner_candidates = [
        p for p in (owner_fp, owner) if p is not None and os.path.exists(p)
    ]
    return try_replay_paths(owner_candidates, fingerprint, replay, seen_inodes)


def link_artifact(src: str, dst: str) -> bool:
    """Make `dst` the same file as `src`: a hard link, a copy if `src`
    is on another filesystem. True if `dst` now exists."""
    # Unique per attempt: ranks on hosts sharing a cache root can share a
    # PID, and a shared name could make the copy fallback write through
    # another rank's hard link.
    tmp = f"{dst}.{uuid.uuid4().hex}.tmp"
    try:
        # Already linked (e.g. a bucket replayed from the store): rename
        # onto a link of the same file is a no-op that would leave `tmp`.
        with contextlib.suppress(OSError):
            if os.path.samefile(src, dst):
                return True
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        # rename(2) leaves both names when they are one file already.
        with contextlib.suppress(OSError):
            os.remove(tmp)
        src_fp = src + FP_SUFFIX
        dst_fp = dst + FP_SUFFIX
        if os.path.exists(src_fp):
            fp_tmp = f"{dst_fp}.{uuid.uuid4().hex}.tmp"
            try:
                try:
                    os.link(src_fp, fp_tmp)
                except OSError:
                    shutil.copyfile(src_fp, fp_tmp)
                os.replace(fp_tmp, dst_fp)
                with contextlib.suppress(OSError):
                    os.remove(fp_tmp)
            except OSError as e:
                logger.warning(
                    "[TpuCompilerAdaptor] Failed to link fingerprint sidecar %s: %s",
                    dst_fp,
                    e,
                )
                with contextlib.suppress(OSError):
                    os.remove(fp_tmp)
                with contextlib.suppress(OSError):
                    os.remove(dst_fp)
        else:
            with contextlib.suppress(OSError):
                os.remove(dst_fp)
        return True
    except Exception as e:
        logger.warning("[TpuCompilerAdaptor] Could not link %s to %s: %s", src, dst, e)
        with contextlib.suppress(OSError):
            os.remove(tmp)
        return False
