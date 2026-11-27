#!/bin/bash
# q38 MOED-3 XCHG living-line CPU DEV body (CDK parasim-cpu job, 0 chips; light process, RESET_1127). Pattern: MOED-2's
# q38_moed2/run_p1pe_cpu.sh (credit). Run from the unpacked tree root; writes only under /tmp; no rm.
# Last line 'Q38_XCHG_CPU_SUMMARY PASS|FAIL legs L0=.. L1=.. L2=.. L3=.. L4=.. L5=.. L6=.. ...'; exit code = verdict.
# Every leg starts as 1 (FAIL) and becomes 0 only when it ran and passed (NOT RUN = FAIL). Forms: b1, b3, d1121 (Q38_FORM per process).
#  L0 src hash = q38_moed3/WANT_SRC_XCHG; sha256 pins in q38_moed3/PINS_XCHG (9 form files x 3 forms + the kit)
#  L1 syntax: ast.parse of the pinned python files; bash -n of this body
#  L2 key-off jaxpr identity per form vs the 87d0ff36f6 P1 form kernel / adapter (rows 64/96/112/192/288 x FOLD xla/kernel = 10
#     each); NEG / SHIFT identical, M1 BODY differs, ROW-EXIT on differs (-rowrs, all_gather) at all-to-all rows and is identical
#     at 192 (AR2D), MFC on differs (_ps, psum)
#  L3 key parse, moe_ar_h8 config, compile-cache factors per key (key only when set), off path imports nothing; controls M2a/b/c
#  L4 CPU interpreter per form (b1 rows 64,288; b3 112; d1121 96,192) x FOLD xla/kernel: ROW-EXIT bitwise vs flat + live negative +
#     engagement + mutant M4; MFC partial model bitwise (all-to-all rows) / tol (AR2D rows), H8 bitwise its model, XLA psum within
#     tol, engagement, mutant M5
#  L5 deviceless tpu7x:2x2x1 AOT per form at its band row (b1 288, b3 112, d1121 192) x FOLD xla/kernel x {off, RX, MFC-xla, MFC-h8}
#  L6 src hash unchanged across the run
set -u
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 ALLOW_MULTIPLE_LIBTPU_LOAD=1 PYTHONUNBUFFERED=1
unset FUSED_MOE_DECODE_KERNEL_PRIME_EARLY FUSED_MOE_DECODE_KERNEL_AR2D_PAD FUSED_MOE_DECODE_KERNEL_AR2D_SPLIT \
  FUSED_MOE_DECODE_KERNEL_ROW_RS_2D FUSED_MOE_DECODE_ROW_EXIT VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS VLLM_TPU_MOE_DECODE_AR_REDUCE \
  VLLM_TPU_DECODE_TP_AR VLLM_TPU_DECODE_TP_AR_MAX_ROWS Q38_OXPD_FORM
SRCH() { find src -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha1sum | sha1sum | cut -c1-10; }
L0=1; L1=1; L2=1; L3=1; L4=1; L5=1; L6=1
C=q38_moed3/xchg_cpu_checks.py
FORMS="b1 b3 d1121"
WANT_SRC=$(cat q38_moed3/WANT_SRC_XCHG)
S0=$(SRCH); p0=0; [ "$S0" = "$WANT_SRC" ] || p0=1
np=0
PYF=""
while read -r f h; do
  np=$((np + 1))
  got=$(sha256sum < "$f" | cut -c1-64)
  [ "$got" = "$h" ] || { p0=1; echo "Q38_XCHG_CPU L0 PIN MISMATCH $f ${got:0:16} != ${h:0:16}"; }
  case "$f" in *.py) PYF="$PYF $f" ;; esac
done < q38_moed3/PINS_XCHG
[ "$np" -ge 32 ] || p0=1
L0=$p0
echo "Q38_XCHG_CPU L0 src $S0 (want $WANT_SRC), $np sha256 pins: $([ $L0 = 0 ] && echo ok || echo MISMATCH)"
echo "Q38_XCHG_CPU start $(date -u +%FT%TZ) commit $(cat COMMIT 2>/dev/null) nproc $(nproc)"
python3 -c "import jax, numpy; print('Q38_XCHG_CPU versions jax', jax.__version__, 'numpy', numpy.__version__)" 2>&1 | tail -1
python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('Q38_XCHG_CPU L1 parsed', len(sys.argv) - 1)" \
  $PYF; a1=$?
bash -n q38_moed3/run_xchg_cpu.sh; a2=$?
L1=$(( a1 | a2 )); echo "Q38_XCHG_CPU L1 parse=$a1 body=$a2 -> rc=$L1"
p2=0
for F in $FORMS; do
  env Q38_FORM=$F JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8" PYTHONPATH=src timeout -s KILL 2400 \
    python3 -B $C ident $F > /tmp/xchg_ident_$F.log 2>&1; r=$?
  grep -a "^XCHG_FORM\|^XCHG_IDENT\|^XCHG_CPU_IDENT" /tmp/xchg_ident_$F.log | cut -c1-900
  grep -aq "^XCHG_CPU_IDENT $F 10/10 -> PASS$" /tmp/xchg_ident_$F.log || r=1
  [ $r = 0 ] || { p2=1; tail -30 /tmp/xchg_ident_$F.log | cut -c1-1500; }
  echo "Q38_XCHG_CPU L2 $F rc=$r"
done
L2=$p2; echo "Q38_XCHG_CPU L2 rc=$L2"
p3=0
for F in $FORMS; do
  env Q38_FORM=$F JAX_PLATFORMS=cpu PYTHONPATH=src timeout -s KILL 600 python3 -B $C env $F > /tmp/xchg_env_$F.log 2>&1; r=$?
  grep -a "^XCHG_FORM\|^XCHG_ENV\|^XCHG_CPU_ENV" /tmp/xchg_env_$F.log | cut -c1-600
  grep -aq "^XCHG_CPU_ENV $F controls 3/3 killed -> PASS$" /tmp/xchg_env_$F.log || r=1
  [ $r = 0 ] || { p3=1; tail -25 /tmp/xchg_env_$F.log | cut -c1-1200; }
  echo "Q38_XCHG_CPU L3 $F rc=$r"
done
L3=$p3; echo "Q38_XCHG_CPU L3 rc=$L3"
p4=0; t0=$(date +%s)
for FRG in b1:64,288:3600 b3:112:2400 d1121:96,192:3600; do
  F=${FRG%%:*}; RG=${FRG#*:}; R=${RG%%:*}; G=${RG#*:}
  env Q38_FORM=$F JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false" PYTHONPATH=src \
    timeout -s KILL $G python3 -B $C interp $F $R > /tmp/xchg_interp_$F.log 2>&1; r=$?
  grep -a "^XCHG_FORM\|^XCHG_INTERP\|^XCHG_CPU_INTERP" /tmp/xchg_interp_$F.log | cut -c1-900
  grep -aq "^XCHG_CPU_INTERP $F .* -> PASS$" /tmp/xchg_interp_$F.log || r=1
  [ $r = 0 ] || { p4=1; tail -30 /tmp/xchg_interp_$F.log | cut -c1-1500; }
  echo "Q38_XCHG_CPU L4 $F rows $R rc=$r wall $(( $(date +%s) - t0 ))s"
done
L4=$p4; echo "Q38_XCHG_CPU L4 rc=$L4"
p5=0; t0=$(date +%s)
for FR in b1:288 b3:112 d1121:192; do
  F=${FR%%:*}; R=${FR#*:}
  env -u JAX_PLATFORMS Q38_FORM=$F TPU_ACCELERATOR_TYPE=tpu7x-8 PYTHONPATH=src timeout -s KILL 2400 \
    python3 -B $C aot $F $R > /tmp/xchg_aot_$F.log 2>&1; r=$?
  grep -a "^XCHG_FORM\|^XCHG_AOT\|^XCHG_CPU_AOT" /tmp/xchg_aot_$F.log | cut -c1-900
  grep -aq "^XCHG_CPU_AOT $F rows $R 8/8 -> PASS$" /tmp/xchg_aot_$F.log || r=1
  [ $r = 0 ] || { p5=1; tail -25 /tmp/xchg_aot_$F.log | cut -c1-1500; }
  echo "Q38_XCHG_CPU L5 $F rows $R rc=$r wall $(( $(date +%s) - t0 ))s"
done
L5=$p5; echo "Q38_XCHG_CPU L5 rc=$L5"
S1=$(SRCH); L6=0; [ "$S1" = "$S0" ] || L6=1
echo "Q38_XCHG_CPU L6 src at end $S1 (start $S0): $([ $L6 = 0 ] && echo unchanged || echo CHANGED)"
V=PASS; for p in $L0 $L1 $L2 $L3 $L4 $L5 $L6; do [ "$p" = 0 ] || V=FAIL; done
echo "Q38_XCHG_CPU_SUMMARY $V legs L0=$L0 L1=$L1 L2=$L2 L3=$L3 L4=$L4 L5=$L5 L6=$L6 commit $(cat COMMIT 2>/dev/null) src $S0"
[ $V = PASS ]
