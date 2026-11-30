#!/bin/bash
# q38 FP4D living-line CPU check body (CDK parasim-cpu job, 0 chips; DSTEP lane FP4D-3 for DSTEP-BUILD-2; light dev process). Cut from
# q38_fp4d/run_fp4d_cpu.sh of q38-fp4d1 c008f480b9 (FP4D-2; pattern MOE1P q38_moe1p/run_moe1p_cpu.sh, credit MOE1P / DMOE-M). Run from
# the unpacked tree root; writes only under /tmp. Last line Q38_FP4D_LIVE_CPU_SUMMARY PASS|FAIL ...; exit code = verdict. Every leg
# starts as 1 (FAIL) and becomes 0 only when it ran and passed (NOT RUN = FAIL). Flag under test: VLLM_TPU_FP4_DECODE_EXPERTS (default off).
#  P0  src hash = q38_fp4d/WANT_SRC_FP4D; sha256 pins in q38_fp4d/PINS_FP4D (>= 14 lines)
#  P1  ast.parse of the 9 edited form files (adapter / kernel / tpu_compiler of b1, b3, d1121) + the 4 test files; bash -n of this body;
#      in each form: the flag key once, the engagement marker 'q38 FP4D FP4_DECODE_EXPERTS engaged' once, the compile-factor key once
#  Lb1 / Lb3 / Ld1121  tests/q38_fp4d/live_fp4d_checks.py under Q38_FORM=<form> (legs L0-L7 on 8 host devices); the form gate line
#      names <form>, and the last FP4D-LIVE line is exactly 'FP4D-LIVE <form> PASS legs L0=0 L1=0 L2=0 L3=0 L4=0 L5=0 L6=0 L7=0'
#  P5  src hash unchanged across the run
# The deviceless tpu7x AOT of the fp4 kernel is q38-cpu-fp4d1-chk1's leg P3 (the kernel bytes, sha256 642d866e, are identical here).
set -u
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 ALLOW_MULTIPLE_LIBTPU_LOAD=1 PYTHONUNBUFFERED=1
SRCH() { find src -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha1sum | sha1sum | cut -c1-10; }
P0=1; P1=1; LB1=1; LB3=1; LD1121=1; P5=1
T=tests/q38_fp4d/live_fp4d_checks.py
FORMS="b1 b3 d1121"
WANT_SRC=$(cat q38_fp4d/WANT_SRC_FP4D)
S0=$(SRCH); p0=0; [ "$S0" = "$WANT_SRC" ] || p0=1
np=0
while read -r f h; do
  np=$((np + 1))
  got=$(sha256sum < "$f" | cut -c1-64)
  [ "$got" = "$h" ] || { p0=1; echo "Q38_FP4D_LIVE_CPU P0 PIN MISMATCH $f ${got:0:16} != ${h:0:16}"; }
done < q38_fp4d/PINS_FP4D
[ "$np" -ge 14 ] || p0=1
P0=$p0
echo "Q38_FP4D_LIVE_CPU P0 src $S0 (want $WANT_SRC), $np sha256 pins: $([ $P0 = 0 ] && echo ok || echo MISMATCH)"
echo "Q38_FP4D_LIVE_CPU start $(date -u +%FT%TZ) commit $(cat COMMIT 2>/dev/null) nproc $(nproc)"
python3 -c "import jax, numpy; print('Q38_FP4D_LIVE_CPU versions jax', jax.__version__, 'numpy', numpy.__version__)" 2>&1 | tail -1
FILES=""
for f in $FORMS; do
  d=src/vllm_torchtpu/_forms/$f/vllm_torchtpu
  FILES="$FILES $d/layers/adapter/fused_moe_decode.py $d/kernels/experimental/fused_moe_decode/fused_moe_decode_kernel.py $d/compilation/tpu_compiler.py"
done
python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" $FILES $T tests/q38_fp4d/tpu_bench_fp4d.py \
  tests/q38_fp4d/fixtures/base_fused_moe_decode_kernel.py tests/q38_fp4d/fixtures/base_adapter_fused_moe_decode.py; a1=$?
bash -n q38_fp4d/run_fp4d_live_cpu.sh; a2=$?
a3=0
for f in $FORMS; do
  d=src/vllm_torchtpu/_forms/$f/vllm_torchtpu
  nk=$(grep -c '^FP4_EXPERTS_ENV = "VLLM_TPU_FP4_DECODE_EXPERTS"$' $d/layers/adapter/fused_moe_decode.py)
  ne=$(grep -c '^FP4_ENGAGED = "q38 FP4D FP4_DECODE_EXPERTS engaged"$' $d/layers/adapter/fused_moe_decode.py)
  nc=$(grep -c 'factors\["VLLM_TPU_FP4_DECODE_EXPERTS"\] = ' $d/compilation/tpu_compiler.py)
  echo "Q38_FP4D_LIVE_CPU P1 form $f flag_key=$nk engagement_marker=$ne compile_key=$nc (want 1 1 1)"
  { [ "$nk" = 1 ] && [ "$ne" = 1 ] && [ "$nc" = 1 ]; } || a3=1
done
P1=$(( a1 | a2 | a3 ))
echo "Q38_FP4D_LIVE_CPU P1 parse=$a1 body=$a2 markers=$a3 -> rc=$P1"
mkdir -p /tmp/flive
for f in $FORMS; do
  t0=$(date +%s)
  env Q38_FORM=$f JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false" PYTHONPATH=src \
    timeout -s KILL 2400 python3 -B $T > /tmp/flive/$f.log 2>&1; r=$?
  echo "Q38_FP4D_LIVE_CPU L$f rc=$r wall $(( $(date +%s) - t0 ))s"
  grep -a "^FP4D-LIVE \|^q38 form gate" /tmp/flive/$f.log | cut -c1-700
  [ $r = 0 ] || tail -40 /tmp/flive/$f.log | cut -c1-1500
  v=$r
  grep -aq "^q38 form gate: Q38_FORM=$f, " /tmp/flive/$f.log || v=1
  last=$(grep -a '^FP4D-LIVE ' /tmp/flive/$f.log | tail -1)
  [ "$last" = "FP4D-LIVE $f PASS legs L0=0 L1=0 L2=0 L3=0 L4=0 L5=0 L6=0 L7=0" ] || v=1
  case $f in b1) LB1=$v ;; b3) LB3=$v ;; d1121) LD1121=$v ;; esac
  echo "Q38_FP4D_LIVE_CPU L$f -> rc=$v"
done
S1=$(SRCH); P5=0; [ "$S1" = "$S0" ] || P5=1
echo "Q38_FP4D_LIVE_CPU P5 src at end $S1 (start $S0): $([ $P5 = 0 ] && echo unchanged || echo CHANGED)"
V=PASS; for p in $P0 $P1 $LB1 $LB3 $LD1121 $P5; do [ "$p" = 0 ] || V=FAIL; done
echo "Q38_FP4D_LIVE_CPU_SUMMARY $V legs P0=$P0 P1=$P1 Lb1=$LB1 Lb3=$LB3 Ld1121=$LD1121 P5=$P5 commit $(cat COMMIT 2>/dev/null) src $S0"
[ $V = PASS ]
