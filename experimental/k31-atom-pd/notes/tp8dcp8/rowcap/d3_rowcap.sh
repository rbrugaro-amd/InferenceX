#!/bin/bash
# d3_rowcap.sh: D3 (notes/tp8dcp8/validate/d3_mono_solo_decode.sh) for the mono row cap
# (notes/TP8_DCP8_MONO_ROWCAP_2026-12-10.md): one standalone TP8/DCP8 decode (Mooncake consumer built, no transfers),
# real-AL GSM8K, then the decode-step bench at B = $BS (default 4 8 12 16), 100K context.
# From the login node:
#   RUNNER=s1 IP=10.245.158.53 [D3_DECODE_SRC=<tree>] [D3_OVR=<override>] [LABEL=..] bash notes/tp8dcp8/rowcap/d3_rowcap.sh
# Defaults: tree src/atom-k31-tp8-decode-r2c, override overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench-rowcap80.yaml.
# Pass: "Kimi-K3 mono decode on", no "mono decode off", "declined a step" only for prefill (no 65 .. 80-row widths),
# GSM8K >= 0.95, no hang.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "d3_rowcap: $v is required"; exit 2; }; done
BS=${BS:-4 8 12 16}
SRC=${D3_DECODE_SRC:-$W/src/atom-k31-tp8-decode-r2c}
OVR=${D3_OVR:-$W/overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench-rowcap80.yaml}
cd $W
out=$(FIRST_ONLY=1 KEEP_CONNECTOR=1 SOLO_PREFILL_IPS=192.0.2.1 SOLO_DECODE_PAD=192.0.2.3 DECODE_ATOM_SRC=$SRC \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 IMAGE_PROFILE=nightly1204 \
  LOCAL_OVERRIDE=$OVR SYNTHETIC_AL=off DECODE="$RUNNER:$IP" CONC=${CONC:-8} GSM8K_N=${GSM8K_N:-400} CLIENT=0 \
  bash $DRV/dp_solo_launch.sh ${LABEL:-k31-tp8-rowcap80-r2c})
echo "$out"; RUN_DIR=$(echo "$out" | awk '/^launched/{print $2}')
[ -n "$RUN_DIR" ] || { echo "d3_rowcap: no run dir"; exit 1; }
echo "SRC=$SRC OVERRIDE=$OVR BS=$BS" > $RUN_DIR/VALIDATE_PARAMS
PORT=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['solo']['port'])")
cat <<CMD | $RUNNER_DIR/q $RUNNER rowcap-bench-$(basename $RUN_DIR)
source $VAL/common.sh
until grep -qE "CLIENT=0: server left up|FATAL" $RUN_DIR/arm.log 2>/dev/null; do sleep 30; done
L=$RUN_DIR/decode0/server.log
acc=\$(gsm8k_acc $RUN_DIR)
for b in $BS; do DEC_B=\$b DEC_CTX=100000 python3 $DRV/ppbench/prefill_profile_bench.py localhost:$PORT $RUN_DIR/bench/b\$b decode > $RUN_DIR/bench_b\$b.log 2>&1 || echo "decode B=\$b failed" >> $RUN_DIR/arm.log; sleep 10; done
{ grep -ac "mono decode wrapper installed" \$L | sed 's/^/wrapper installed lines: /'
  grep -ac "Kimi-K3 mono decode on" \$L | sed 's/^/mono on lines: /'
  grep -a "mono decode off" \$L | head -3
  grep -a "declined a step" \$L | sed 's/.*declined a step/declined a step/' | sort | uniq -c
  grep -aE "Traceback|RuntimeError|gave up|hang" \$L | head -5; } > $RUN_DIR/mono_grep.txt
wide=\$(grep -aE "declined a step: (6[5-9]|7[0-9]|80) rows" \$L | head -1)
if grep -q "mono on lines: [1-9]" $RUN_DIR/mono_grep.txt && ! grep -aq "mono decode off" \$L && [ -z "\$wide" ] && python3 -c "import sys; sys.exit(0 if float('\${acc:-0}') >= 0.95 else 1)"; then
  verdict $RUN_DIR d3-rowcap PASS "mono on, no 65-80-row declines, gsm8k \$acc"
else verdict $RUN_DIR d3-rowcap FAIL "see mono_grep.txt (\$wide), gsm8k \${acc:-none}"; fi
[ "\${KEEP_UP:-0}" = 1 ] || { docker rm -f $CPREFIX-decode0 >/dev/null 2>&1; docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG_NIGHTLY -R \$(id -u):\$(id -g) /r; }
CMD
echo "queued bench for $RUN_DIR"
