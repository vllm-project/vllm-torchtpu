# SPDX-License-Identifier: Apache-2.0
"""MKB bench harness (mkb/tools): AOT copy parser, plug-in resolution, and the microbench in smoke mode (2 CPU
devices, Pallas interpret): ka_seq vs ka_loop bitwise through the harness, plus a negative control.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import pytest

jax = pytest.importorskip("jax")

from vllm_torchtpu.kernels.experimental.mkb.tools import aot_sweep, cases, mb  # noqa: E402

HLO = """HloModule m, entry_computation_layout={(f8e4m3fn[1024,6144]{1,0:T(32,128)(4,1)})->bf16[8,6144]}

%copy_fusion.5 (input.5: f8e4m3fn[1024,6144]) -> f8e4m3fn[1024,6144] {
  %input.5 = f8e4m3fn[1024,6144]{1,0:T(32,128)(4,1)S(1)} parameter(0)
  ROOT %copy.100 = f8e4m3fn[1024,6144]{1,0:T(8,128)(4,1)} copy(%input.5)
}

%copy_fusion.6 (input.6: f4e2m1fn[4,128,9216,768]) -> f4e2m1fn[128,9216,768] {
  ROOT %copy.101 = f4e2m1fn[128,9216,768]{3,2,1,0} copy(%input.6)
}

ENTRY %main (p0: f8e4m3fn[1024,6144]) -> bf16[8,6144] {
  %copy-start = (f8e4m3fn[1024,6144]{1,0:T(32,128)(4,1)S(1)}, f8e4m3fn[1024,6144]{1,0}, u32[]{:S(2)}) copy-start(%p0), cross_program_prefetch_index=0
  %fusion.69 = f8e4m3fn[1024,6144]{1,0:T(8,128)(4,1)} fusion(%b), kind=kLoop, output_to_operand_aliasing={{}: (0, {})}, calls=%copy_fusion.5
  %fusion.70 = f4e2m1fn[128,9216,768]{3,2,1,0} fusion(%t), kind=kLoop, calls=%copy_fusion.6
  %copy.7 = f32[4,128,72,768]{3,2,1,0} copy(%ts)
}
"""


def test_hlo_copies():
    case = cases.ka_loop(8, cases.served(layers=4))
    wcop, scop, big = aot_sweep.hlo_copies(HLO, case, 1.0)
    # in-place VMEM relayout and the cross-program prefetch are skipped; the fp4 layer slice and f32 stack count
    assert len(scop) == 2 and len(wcop) == 2 and len(big) == 2, (wcop, scop, big)
    assert any("tw[l]" in w for w in wcop) and any("(ts)" in w for w in wcop)


def test_resolve():
    assert cases.resolve("ka_loop") is cases.ka_loop
    f = cases.resolve("fn:ka:vllm_torchtpu.kernels.experimental.mkb.tools.cases:_drop_in")
    c = f(8, cases.smoke())
    assert c.family == "ka" and c.name == "_drop_in"
    s = cases.resolve("stage:attn:vllm_torchtpu.kernels.experimental.mkb.attn_stage:fused_standalone")
    assert s.func is cases.attn_stage
    assert cases.resolve("vllm_torchtpu.kernels.experimental.mkb.tools.cases:ka_seq") is cases.ka_seq


def _pair(capsys, extra=()):
    mb.main(["--smoke", "--tokens", "8", "--arms", "ka_seq,ka_loop", "--pairs", "ka_seq:ka_loop", *extra])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("MB {")]
    import json
    recs = [json.loads(ln[3:]) for ln in lines]
    assert all("err" not in r for r in recs), recs
    return [r for r in recs if "pair" in r][0], recs


def test_mb_smoke_ka_pair_bitwise(capsys):
    pair, recs = _pair(capsys)
    assert pair["bitwise"], pair
    assert all(r.get("chain_ok") for r in recs if "arm" in r)


def test_mb_smoke_negctl(capsys, monkeypatch):
    # the loop sees a different seed for the stacks only: built from other per-layer arrays -> must differ
    orig = cases.ka_stacked_operands

    def perturbed(t, cfg):
        ops = orig(t, cfg)
        for o in ops:
            if o.name == "norm_w":
                o.stack = tuple(cases.Operand(x.name + "_neg", x.shape, x.dtype, x.sharded, x.init) for x in o.stack)
        return ops
    monkeypatch.setattr(cases, "ka_stacked_operands", perturbed)
    pair, _ = _pair(capsys)
    assert not pair["bitwise"], pair
