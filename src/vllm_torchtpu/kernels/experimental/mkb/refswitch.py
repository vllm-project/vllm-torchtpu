# SPDX-License-Identifier: Apache-2.0
"""A layer-indexed choice among same-shaped HBM refs, for programs whose per-layer operands are separate buffers.

The served c48 / c56 MSA caches are per-layer arrays (the layer-major KV stacks are refused for the DCP 4
head-parallel ops), while a whole-step program walks the layers with a traced index (lax.fori_loop over periods).
SwitchRef(refs, idx) stands for refs[idx]: `.at[...]`, `.bitcast`, `.reshape` map over every ref, and inside
`patched()` pltpu.make_async_copy with a SwitchRef source or destination returns a copy whose start() issues the
DMA of the chosen ref (a binary tree of pl.when on idx: log2(len(refs)) scalar compares per start) and whose wait()
waits on refs[0]'s descriptor (same semaphore, same shapes / bytes: a DMA wait only counts the destination bytes on
the semaphore). Kernel bodies that touch their HBM operands only through pltpu.make_async_copy (the MSA write,
indexer, DCP 4 stage and the MKB stage bodies) then run unchanged on a SwitchRef. Same copies, same bits.
"""

import contextlib
import threading

import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_ORIG = pltpu.make_async_copy
_LOCK = threading.RLock()
_DEPTH = [0]


class SwitchRef:
    """refs[idx] for a traced int32 scalar idx (refs: same shape and dtype)."""

    def __init__(self, refs, idx):
        refs = tuple(refs)
        assert refs, "SwitchRef of no refs"
        s0, d0 = tuple(refs[0].shape), refs[0].dtype
        for r in refs[1:]:
            assert tuple(r.shape) == s0 and r.dtype == d0, ("SwitchRef: refs differ", tuple(r.shape), s0, r.dtype, d0)
        self.refs, self.idx = refs, idx

    @property
    def shape(self):
        return self.refs[0].shape

    @property
    def dtype(self):
        return self.refs[0].dtype

    @property
    def ndim(self):
        return len(self.refs[0].shape)

    @property
    def at(self):
        return _At(self)

    def bitcast(self, dtype):
        return SwitchRef([r.bitcast(dtype) for r in self.refs], self.idx)

    def reshape(self, *shape):
        return SwitchRef([r.reshape(*shape) for r in self.refs], self.idx)

    def __getitem__(self, key):
        raise TypeError("SwitchRef: a load from a layer-switched HBM ref (only DMA copies are switched)")

    def __setitem__(self, key, value):
        raise TypeError("SwitchRef: a store to a layer-switched HBM ref (only DMA copies are switched)")


class _At:
    def __init__(self, s):
        self.s = s

    def __getitem__(self, key):
        return SwitchRef([r.at[key] for r in self.s.refs], self.s.idx)


def _pick(x, i):
    return x.refs[i] if isinstance(x, SwitchRef) else x


class SwitchCopy:
    """make_async_copy(src, dst, sem) with a SwitchRef src and / or dst."""

    def __init__(self, src, dst, sem):
        sw = [x for x in (src, dst) if isinstance(x, SwitchRef)]
        n = len(sw[0].refs)
        assert all(len(x.refs) == n and x.idx is sw[0].idx for x in sw), "SwitchCopy: src / dst switch differ"
        self.src, self.dst, self.sem, self.n, self.idx = src, dst, sem, n, sw[0].idx

    def _desc(self, i):
        return _ORIG(_pick(self.src, i), _pick(self.dst, i), self.sem)

    def start(self, priority: int = 0, **kw):
        idx = jnp.asarray(self.idx, jnp.int32)

        def tree(lo, hi):
            if hi - lo == 1:
                self._desc(lo).start(priority=priority, **kw)
                return
            mid = (lo + hi) // 2

            @pl.when(idx < mid)
            def _():
                tree(lo, mid)

            @pl.when(idx >= mid)
            def _():
                tree(mid, hi)
        tree(0, self.n)

    def wait(self):
        self._desc(0).wait()

    def wait_recv(self):
        self._desc(0).wait_recv()


def make_async_copy(src_ref, dst_ref, sem):
    if isinstance(src_ref, SwitchRef) or isinstance(dst_ref, SwitchRef):
        return SwitchCopy(src_ref, dst_ref, sem)
    return _ORIG(src_ref, dst_ref, sem)


@contextlib.contextmanager
def patched():
    """pltpu.make_async_copy understands SwitchRef inside the block (re-entrant; other refs: the original)."""
    with _LOCK:
        if _DEPTH[0] == 0:
            pltpu.make_async_copy = make_async_copy
        _DEPTH[0] += 1
        try:
            yield
        finally:
            _DEPTH[0] -= 1
            if _DEPTH[0] == 0:
                pltpu.make_async_copy = _ORIG
