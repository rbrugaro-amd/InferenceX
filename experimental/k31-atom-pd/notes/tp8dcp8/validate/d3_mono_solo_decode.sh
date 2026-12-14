#!/bin/bash
# D3 (plan item #4, mono note section 7 step 1) on the r2 decode tree: one standalone TP8/DCP8 decode with its Mooncake
# consumer built (no transfers), real-AL GSM8K 400, then the decode-step bench at B = 4 / 8 / 12, 100K context.
# From the login node (~0.75 h per arm, 1 node):
#   RUNNER=<role> IP=<node ip> [ARM=mono|off] bash notes/tp8dcp8/validate/d3_mono_solo_decode.sh
# ARM=mono (default): the R2 override (decode ATOM_K3_MONO_DCP_PD_DECODE=1). ARM=off: the same tree with the plain C64
# override (flag unset, mono refused at "KV connector mooncake"), for the step A/B. Run the arms one after the other.
# Pass (mono arm): "Kimi-K3 mono decode wrapper installed (TP8)", "Kimi-K3 mono decode on" (the runner bound: the wrapper
# alone is not mono, the bind refuses later at the first eligible step), no "Kimi-K3 mono decode off", "declined a step" only for
# prefill / > 64-row widths, GSM8K >= 0.95, no hang; then -2.5 ms/step or better at B <= 12 against the off arm.
# D3_DECODE_SRC=<ATOM tree> picks the decode tree (default $DECODE_R2, src/atom-k31-tp8-decode-r2).
# The TP8 decode GEMM tables are not mounted here (dp_solo_launch.sh has no hook), in both arms alike.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "d3: $v is required"; exit 2; }; done
ARM=${ARM:-mono}
case $ARM in
  mono) OVR=${D3_OVR_MONO:-$R2_OVERRIDE} ;;
  off) OVR=${D3_OVR_OFF:-$W/overrides/nightly-tp8dcp8-1p2d-gtttier-c64.yaml} ;;
  *) echo "d3: ARM must be mono or off"; exit 2 ;;
esac
cd $W
out=$(FIRST_ONLY=1 KEEP_CONNECTOR=1 SOLO_PREFILL_IPS=192.0.2.1 SOLO_DECODE_PAD=192.0.2.3 DECODE_ATOM_SRC=${D3_DECODE_SRC:-$DECODE_R2} \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 IMAGE_PROFILE=nightly1204 \
  LOCAL_OVERRIDE=$OVR SYNTHETIC_AL=off DECODE="$RUNNER:$IP" CONC=8 GSM8K_N=${GSM8K_N:-400} CLIENT=0 \
  bash $DRV/dp_solo_launch.sh ${LABEL:-k31-tp8-d3-mono-solo-$ARM})
echo "$out"; RUN_DIR=$(echo "$out" | awk '/^launched/{print $2}')
[ -n "$RUN_DIR" ] || { echo "d3: no run dir"; exit 1; }
echo "ARM=$ARM OVERRIDE=$OVR" > $RUN_DIR/VALIDATE_PARAMS
PORT=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['solo']['port'])")
cat <<CMD | $RUNNER_DIR/q $RUNNER d3-bench-$(basename $RUN_DIR)
source $VAL/common.sh
until grep -qE "CLIENT=0: server left up|FATAL" $RUN_DIR/arm.log 2>/dev/null; do sleep 30; done
L=$RUN_DIR/decode0/server.log
{ grep -ac "mono decode wrapper installed" \$L | sed 's/^/wrapper installed lines: /'
  grep -ac "Kimi-K3 mono decode on" \$L | sed 's/^/mono on lines: /'
  grep -a "mono decode off" \$L | head -3
  grep -a "declined a step" \$L | sed 's/.*declined a step/declined a step/' | sort | uniq -c
  grep -a "PD-LANDING" \$L | head -2; } > $RUN_DIR/mono_grep.txt
acc=\$(gsm8k_acc $RUN_DIR)
for b in 4 8 12; do DEC_B=\$b DEC_CTX=100000 python3 $DRV/ppbench/prefill_profile_bench.py localhost:$PORT $RUN_DIR/bench/b\$b decode > $RUN_DIR/bench_b\$b.log 2>&1 || echo "decode B=\$b failed" >> $RUN_DIR/arm.log; done
if [ "$ARM" = mono ]; then
  if grep -q "wrapper installed lines: [1-9]" $RUN_DIR/mono_grep.txt && grep -q "mono on lines: [1-9]" $RUN_DIR/mono_grep.txt && ! grep -aq "mono decode off" \$L && python3 -c "import sys; sys.exit(0 if float('\${acc:-0}') >= 0.95 else 1)"; then
    verdict $RUN_DIR d3-mono PASS "wrapper installed, no 'mono decode off', gsm8k \$acc"
  else verdict $RUN_DIR d3-mono FAIL "see mono_grep.txt, gsm8k \${acc:-none}"; fi
else verdict $RUN_DIR d3-off INFO "off arm, gsm8k \${acc:-none}; compare bench/b*/decode.json with the mono arm"; fi
[ "${KEEP_UP:-0}" = 1 ] || { docker rm -f $CPREFIX-decode0 >/dev/null 2>&1; docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG_NIGHTLY -R \$(id -u):\$(id -g) /r; }
CMD
