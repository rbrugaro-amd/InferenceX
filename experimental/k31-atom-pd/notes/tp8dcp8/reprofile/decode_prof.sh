#!/bin/bash
# decode_prof.sh: from the login node. Standalone TP8/DCP8 decode (r2b tree, mono ON, Mooncake consumer built) with the
# torch profiler, as d3_mono_solo_decode.sh, then prefill_profile_bench.py decode at B = $BS (default 4 8 12 16), 100K ctx.
# Traces: decode0/torch_prof/rank_*/ one file per B, in B order (timestamped).
#   RUNNER=s1 IP=<ip> bash notes/tp8dcp8/reprofile/decode_prof.sh
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "decode_prof: $v is required"; exit 2; }; done
BS=${BS:-4 8 12 16}; cd $W
out=$(FIRST_ONLY=1 KEEP_CONNECTOR=1 SOLO_PREFILL_IPS=192.0.2.1 SOLO_DECODE_PAD=192.0.2.3 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2b \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 IMAGE_PROFILE=nightly1204 \
  LOCAL_OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench-prof.yaml SYNTHETIC_AL=off DECODE="$RUNNER:$IP" CONC=8 \
  GSM8K_N=${GSM8K_N:-0} CLIENT=0 bash $DRV/dp_solo_launch.sh ${LABEL:-k31-tp8-reprofile-decode-r2b})
echo "$out"; RUN_DIR=$(echo "$out" | awk '/^launched/{print $2}')
[ -n "$RUN_DIR" ] || { echo "decode_prof: no run dir"; exit 1; }
PORT=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['solo']['port'])")
cat <<CMD | $RUNNER_DIR/q $RUNNER dprof-bench-$(basename $RUN_DIR)
source $VAL/common.sh
until grep -qE "CLIENT=0: server left up|FATAL" $RUN_DIR/arm.log 2>/dev/null; do sleep 30; done
L=$RUN_DIR/decode0/server.log
for b in $BS; do
  DEC_B=\$b DEC_CTX=100000 python3 $DRV/ppbench/prefill_profile_bench.py localhost:$PORT $RUN_DIR/bench/b\$b decode > $RUN_DIR/bench_b\$b.log 2>&1 || echo "decode B=\$b failed" >> $RUN_DIR/arm.log
  sleep 20; done
{ grep -ac "mono decode wrapper installed" \$L | sed 's/^/wrapper installed lines: /'
  grep -ac "Kimi-K3 mono decode on" \$L | sed 's/^/mono on lines: /'
  grep -a "mono decode off" \$L | head -3
  grep -a "declined a step" \$L | sed 's/.*declined a step/declined a step/' | sort | uniq -c; } > $RUN_DIR/mono_grep.txt
verdict $RUN_DIR decode-prof INFO "B=$BS captured"
[ "\${KEEP_UP:-0}" = 1 ] || { docker rm -f $CPREFIX-decode0 >/dev/null 2>&1; docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG_NIGHTLY -R \$(id -u):\$(id -g) /r; }
CMD
echo "queued bench for $RUN_DIR"
