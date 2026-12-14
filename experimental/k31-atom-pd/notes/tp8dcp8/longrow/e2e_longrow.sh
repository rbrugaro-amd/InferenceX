#!/bin/bash
# e2e_longrow.sh <label> <off|on>: standalone TP8/DCP8 decode on node 177 (runner b1), as the rowcap D3 bench
# (notes/tp8dcp8/rowcap/d3_rowcap.sh: tree r2c, mono on to 80 rows, Mooncake consumer built, DSpark real AL), with the
# aiter long-row top-k overlay mounted on the decode (NIGHTLY_AITER), the flag AITER_TOPK_DECODE_LONG_ROW_SPLIT off or on.
# Then the long-mix bench (longmix_bench.py): B=16 at 131K with and without one 752K request, twice each, prompts built
# from AIPerf's Shakespeare corpus as the AgentX weka loader builds them (64-token slices).
# From the login node, holding runs/node177.lock: bash notes/tp8dcp8/longrow/e2e_longrow.sh <label> on
# DUMP=1 (pass it to the queued job via the environment of this script): also a B=17 eager pass that dumps logits;
# PROF=1: also a long752k pass with a torch-profiler window.
# Env: GSM8K_N (default 400 for on, 0 for off), D3_DECODE_SRC (default src/atom-k31-tp8-decode-r2d-topk), AITER_OV
# (default src/aiter-topk-longrow-ov; "none" mounts no aiter overlay).
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
LABEL=$1; ARM=$2
RUNNER=b1; IP=10.245.152.178
SRC=${D3_DECODE_SRC:-$W/src/atom-k31-tp8-decode-r2d-topk}
AITER_OV=${AITER_OV:-$W/src/aiter-topk-longrow-ov}
case $ARM in
  off*) G=${GSM8K_N:-0} ;;
  on*) G=${GSM8K_N:-400} ;;
  *) echo "arm must be off or on[-suffix]"; exit 2 ;;
esac
OVR=$W/overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench-rowcap80-longrow-$ARM.yaml
NA="decode $AITER_OV"; [ "$AITER_OV" = none ] && NA=""
cd $W
out=$(FIRST_ONLY=1 KEEP_CONNECTOR=1 SOLO_PREFILL_IPS=192.0.2.1 SOLO_DECODE_PAD=192.0.2.3 DECODE_ATOM_SRC=$SRC \
  NIGHTLY_AITER="$NA" \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 IMAGE_PROFILE=nightly1204 \
  LOCAL_OVERRIDE=$OVR SYNTHETIC_AL=off DECODE="$RUNNER:$IP" CONC=8 GSM8K_N=$G CLIENT=0 \
  bash $DRV/dp_solo_launch.sh k31-longrow-$LABEL-$ARM)
echo "$out"; RUN_DIR=$(echo "$out" | awk '/^launched/{print $2}')
[ -n "$RUN_DIR" ] || { echo "e2e_longrow: no run dir"; exit 1; }
echo "ARM=$ARM SRC=$SRC OVERRIDE=$OVR AITER_OV=$AITER_OV" > $RUN_DIR/VALIDATE_PARAMS
PORT=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['solo']['port'])")
{ echo "export DUMP=${DUMP:-0} PROF=${PROF:-0}"; cat <<CMD; } | $RUNNER_DIR/q $RUNNER longmix-$(basename $RUN_DIR)
source $VAL/common.sh
TOKS=$W/scratch/longrow/shakespeare_kimi.json
[ -s \$TOKS ] || docker run --rm --network none --user \$(id -u):\$(id -g) -e HF_HOME=/tmp/hf -v /shared_nfs:/shared_nfs --entrypoint python3 $IMG_NIGHTLY \
  $W/notes/tp8dcp8/longrow/tokenize_corpus.py $W/scratch/longrow/shakespeare.txt \$TOKS > $RUN_DIR/tokenize.log 2>&1
export MIX_CORPUS=\$TOKS
until grep -qE "CLIENT=0: server left up|FATAL" $RUN_DIR/arm.log 2>/dev/null; do sleep 30; done
L=$RUN_DIR/decode0/server.log
mkdir -p $RUN_DIR/bench
B=$W/notes/tp8dcp8/longrow/longmix_bench.py
for rep in 1 2; do
  MIX_B=16 MIX_LONG=0 python3 \$B localhost:$PORT $RUN_DIR/bench/nolong_\$rep.json > $RUN_DIR/bench/nolong_\$rep.log 2>&1 || echo "nolong \$rep failed" >> $RUN_DIR/arm.log
  sleep 15
  MIX_B=16 MIX_LONG=752000 python3 \$B localhost:$PORT $RUN_DIR/bench/long752k_\$rep.json > $RUN_DIR/bench/long752k_\$rep.log 2>&1 || echo "long \$rep failed" >> $RUN_DIR/arm.log
  sleep 20
done
# PROF=1: one more long752k pass with a 2 s torch-profiler window (decode0/torch_prof); its step time is not used
if [ "\${PROF:-0}" = 1 ]; then
  MIX_PROF=1 MIX_B=16 MIX_LONG=752000 python3 \$B localhost:$PORT $RUN_DIR/bench/prof_long752k.json > $RUN_DIR/bench/prof_long752k.log 2>&1 || echo "prof failed" >> $RUN_DIR/arm.log
  sleep 20
fi
# DUMP=1: B=17 (no graph: eager), one 752K request -> ATOM_DCP_TOPK_DUMP writes the real local logits planes
if [ "${DUMP:-0}" = 1 ]; then
  MIX_B=17 MIX_LONG=752000 MIX_SEED=0 python3 \$B localhost:$PORT $RUN_DIR/bench/dump_b17.json > $RUN_DIR/bench/dump_b17.log 2>&1 || echo "dump failed" >> $RUN_DIR/arm.log
  ls -la $RUN_DIR/decode0/topk_dump* >> $RUN_DIR/arm.log 2>&1 || true
fi
{ grep -a "mono decode on\|mono decode off\|mono indexer" \$L | head -4
  grep -aE "Traceback|RuntimeError|gave up" \$L | head -5; } > $RUN_DIR/grep.txt
for f in $RUN_DIR/bench/*.log; do echo "\$(basename \$f): \$(tail -1 \$f | cut -c1-400)"; done >> $RUN_DIR/arm.log
[ "\${KEEP_UP:-0}" = 1 ] || { docker rm -f $CPREFIX-decode0 >/dev/null 2>&1; docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG_NIGHTLY -R \$(id -u):\$(id -g) /r; }
echo "longmix done $RUN_DIR"
CMD
echo "queued longmix for $RUN_DIR"
