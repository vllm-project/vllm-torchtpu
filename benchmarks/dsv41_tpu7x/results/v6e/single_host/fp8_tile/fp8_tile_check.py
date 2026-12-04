"""v6e: the FP8 dense-linear dot fix (kernels/quantized_matmul/util.py fp8_dot), checked through the engine's torch
entry points under torch.compile(backend="tpu"), one chip.

  --dump F     run every exactness case with the current env and save the compiled outputs to F (.npz)
  --compare A B  compare two dumps bit for bit (A = VLLM_TPU_FP8_LINEAR_PALLAS_DOT=0, today's XLA dot)
  --time       loop-slope timing: us/matmul = (t[L2] - t[L1]) / (L2 - L1), NW distinct weights applied in
               sequence, unrolled in one compiled graph, activation changing every pass; min of REPS calls.

ops: prequant = quantized_matmul_prequant (x already fp8 + per-row scale; linear_common.py _prequant_matmul_jax)
     quant    = quantized_matmul with a 1-D weight scale (bf16 x quantized in graph; _quantized_matmul_jax ->
                xla_quantized_matmul)
Data: Gaussian weights quantized per output channel, Gaussian activations quantized per row (prequant) or bf16 (quant).
"""
import argparse
import os
import sys
import time

import numpy as np

SHAPES = {"A": (5120, 4608), "B": (2304, 5120), "C": (5120, 1792), "D": (6144, 25600), "E": (15360, 5120)}
EXACT = [  # (op, shape, rows)
    *[("prequant", "A", r) for r in (1, 2, 5, 8, 13, 16, 24, 32, 48, 64, 70, 96, 192, 256, 384)],
    *[("prequant", s, r) for s in ("B", "C") for r in (4, 13, 16, 48, 64, 96, 192, 256, 384)],
    *[("quant", "A", r) for r in (5, 16, 48, 64, 192, 384)],
    *[("quant", s, r) for s in ("B", "C") for r in (13, 64, 192)],
]
if os.environ.get("LINFIX_SUBSET"):  # every quant case, and a spread of prequant ones
    _keep = {("A", 5), ("A", 16), ("A", 64), ("A", 192), ("A", 384), ("B", 13), ("B", 192), ("C", 13), ("C", 192)}
    EXACT = [c for c in EXACT if c[0] == "quant" or (c[1], c[2]) in _keep]
if os.environ.get("FP8_TILE"):  # the >64 MiB shapes (tiled kernel), and the small ones as a control
    EXACT = [*[(op, s, r) for op in ("prequant", "quant") for s in ("D", "E") for r in (13, 64, 192, 384, 768)],
             ("prequant", "A", 64), ("prequant", "A", 2048), ("quant", "B", 1536)]
TIMED = [("prequant", "A", 64), ("prequant", "A", 192), ("prequant", "B", 64), ("prequant", "C", 64),
         ("prequant", "A", 16), ("prequant", "A", 384), ("quant", "A", 64), ("quant", "B", 64)]
if os.environ.get("FP8_TILE"):
    TIMED = [("quant", s, r) for s in ("D", "E") for r in (64, 192, 384, 768)] + [("prequant", "D", 192), ("prequant", "E", 192)]


def compare(a, b):
    A, B = np.load(a), np.load(b)
    bad = 0
    for key in A.files:
        if key.startswith("meta_"):
            continue
        import ml_dtypes

        # bf16 outputs, compared as raw bits; float views only for the report.
        xb, yb = A[key].view(np.uint16), B[key].view(np.uint16)
        same = xb.shape == yb.shape and np.array_equal(xb, yb)
        x, y = (v.view(ml_dtypes.bfloat16).astype(np.float32) for v in (xb, yb))
        used = (str(A["meta_" + key]), str(B["meta_" + key]))
        extra = "" if same else f" n_diff={int((xb != yb).sum())} of {xb.size} max|d|={float(np.abs(x - y).max()):.4g} max|x|={float(np.abs(x).max()):.4g}"
        bad += not same
        print(f"CMP {key:22s} kernel(off/on)={used[0]}/{used[1]} finite={bool(np.isfinite(x).all())} "
              f"{'BITEXACT' if same else 'DIFFERS'}{extra}", flush=True)
    missing = sorted(set(A.files) ^ set(B.files))
    print(f"CMP total cases={sum(1 for k in A.files if not k.startswith('meta_'))} differing={bad} missing={missing}", flush=True)
    return bad or len(missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--nw", type=int, default=20)
    ap.add_argument("--lens", default="40,120")
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    if args.compare:
        sys.exit(1 if compare(*args.compare) else 0)

    import ml_dtypes
    import torch
    import vllm_torchtpu  # noqa: F401  (env_override: the engine's libtpu defaults)
    import torch_tpu  # noqa: F401
    import jax
    import jax.numpy as jnp
    from vllm_torchtpu.kernels.quantized_matmul import util
    from vllm_torchtpu.layers.adapter.linear_common import quantized_matmul, quantized_matmul_prequant

    dev = torch.device("tpu")
    print(f"{util.FP8_PALLAS_DOT_ENV}={os.environ.get(util.FP8_PALLAS_DOT_ENV)} generation={util._tpu_generation()} "
          f"allow_excess_precision={torch.tpu.allow_excess_precision}", flush=True)
    print("LIBTPU_INIT_ARGS:", os.environ.get("LIBTPU_INIT_ARGS"), flush=True)
    wcache = {}

    def weights(shape, nw):
        if (shape, nw) not in wcache:
            k, n = SHAPES[shape]
            rng = np.random.default_rng({"A": 11, "B": 12, "C": 13, "D": 14, "E": 15}[shape])
            wcache.clear()
            wl, sl = [], []
            for _ in range(nw):  # one weight at a time: the >64 MiB shapes are 0.6 GB each in f32
                wf = rng.standard_normal((k, n), dtype=np.float32) * 0.02
                ws = (np.abs(wf).max(axis=0) / 448.0).astype(np.float32)
                wb = (wf / ws[None, :]).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
                assert not ((wb & 0x7F) == 0x7F).any()
                wl.append(torch.from_numpy(wb).view(torch.float8_e4m3fn).to(dev))
                sl.append(torch.from_numpy(ws).to(dev))
            wcache[(shape, nw)] = (wl, sl)
        return wcache[(shape, nw)]

    def inputs(op, shape, rows, npass):
        k, _ = SHAPES[shape]
        rng = np.random.default_rng(rows * 7 + len(op))
        xf = rng.standard_normal((npass, rows, k), dtype=np.float32)
        if op == "quant":
            return torch.from_numpy(xf).to(torch.bfloat16).to(dev), None
        xs = (np.abs(xf).max(axis=2, keepdims=True) / 448.0).astype(np.float32)
        xb = (xf / xs).clip(-448, 448).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        assert not ((xb & 0x7F) == 0x7F).any()
        return torch.from_numpy(xb.copy()).view(torch.float8_e4m3fn).to(dev), torch.from_numpy(xs).to(dev)

    def plan(shape, rows):
        k, n = SHAPES[shape]
        m = (rows + 7) & ~7
        fp8 = jnp.float8_e4m3fn
        p = util.fp8_dot_plan(jax.ShapeDtypeStruct((m, k), fp8), jax.ShapeDtypeStruct((k, n), fp8))
        return "xla" if p is None else f"{p[0]}{p[1]}"

    def uses_kernel(shape, rows):
        k, n = SHAPES[shape]
        m = (rows + 7) & ~7
        fp8 = jnp.float8_e4m3fn
        return util.fp8_dot_uses_pallas(jnp.zeros((m, k), fp8), jnp.zeros((k, n), fp8))

    class Net(torch.nn.Module):
        def __init__(self, op, w, ws, length, stack):
            super().__init__()
            self.op, self.length, self.stack = op, length, stack
            self.w = torch.nn.ParameterList([torch.nn.Parameter(a, requires_grad=False) for a in w])
            self.ws = torch.nn.ParameterList([torch.nn.Parameter(a, requires_grad=False) for a in ws])

        def one(self, i, x, xs):
            nw = len(self.w)
            if self.op == "quant":
                return quantized_matmul(x[i // nw], self.w[i % nw], self.ws[i % nw])
            return quantized_matmul_prequant(x[i // nw], xs[i // nw], self.w[i % nw], self.ws[i % nw])

        def forward(self, x, xs=None):
            if self.stack:
                return torch.stack([self.one(i, x, xs) for i in range(self.length)])
            acc = self.one(0, x, xs).to(torch.float32)
            for i in range(1, self.length):
                acc = acc + self.one(i, x, xs).to(torch.float32)
            return acc

    def compiled(net):
        torch._dynamo.reset()
        return torch.compile(net, backend="tpu", fullgraph=True, dynamic=False)

    if args.dump:
        out = {}
        for op, shape, rows in EXACT:
            w, ws = weights(shape, 4)
            x, xs = inputs(op, shape, rows, 1)
            f = compiled(Net(op, w, ws, 4, stack=True))
            t0 = time.perf_counter()
            with torch.no_grad():
                y = (f(x) if xs is None else f(x, xs))
                assert y.dtype == torch.bfloat16 and tuple(y.shape) == (4, rows, SHAPES[shape][1]), (y.dtype, y.shape)
                y = y.to(torch.float32).cpu().numpy().astype(ml_dtypes.bfloat16)
            key = f"{op}_{shape}_{rows}"
            out[key] = y
            out["meta_" + key] = np.asarray(plan(shape, rows))
            print(f"DUMP {key:22s} dot={out['meta_' + key]} |y|mean={float(np.abs(y.astype(np.float32)).mean()):.5g} "
                  f"finite={bool(np.isfinite(y.astype(np.float32)).all())} ({time.perf_counter() - t0:.1f}s)", flush=True)
        np.savez(args.dump, **out)
    if args.time:
        l1, l2 = (int(v) for v in args.lens.split(","))
        for op, shape, rows in TIMED:
            w, ws = weights(shape, args.nw)
            x, xs = inputs(op, shape, rows, (l2 + args.nw - 1) // args.nw)
            ts = {}
            for length in (l1, l2):
                f = compiled(Net(op, w, ws, length, stack=False))
                call = (lambda: float(f(x).sum().cpu())) if xs is None else (lambda: float(f(x, xs).sum().cpu()))
                with torch.no_grad():
                    t0 = time.perf_counter()
                    call(); call()
                    warm = time.perf_counter() - t0
                    tt = []
                    for _ in range(args.reps):
                        t0 = time.perf_counter(); call(); tt.append(time.perf_counter() - t0)
                ts[length] = (min(tt), sorted(tt)[len(tt) // 2], warm)
            d = l2 - l1
            print(f"TIME {op:8s} {shape} rows={rows:3d} dot={plan(shape, rows)}: "
                  f"{(ts[l2][0] - ts[l1][0]) / d * 1e6:7.1f} us/matmul (from medians {(ts[l2][1] - ts[l1][1]) / d * 1e6:7.1f}; "
                  f"t{l1}={ts[l1][0] * 1e3:.2f} ms t{l2}={ts[l2][0] * 1e3:.2f} ms; warmup {ts[l1][2]:.0f}s/{ts[l2][2]:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
