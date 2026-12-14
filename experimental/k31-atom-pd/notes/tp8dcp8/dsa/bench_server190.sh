#!/bin/bash
# bench_server190.sh: notes/tp8dcp8/k2bw/bench_server.sh on node 190 (runner s1) under runs/node190.lock (lock190.sh).
# From the login node, after preflight190 + take_lock190 (lock190.sh); the node job drops the lock at the end unless DROP=0 (chained runs in one hold):
#   RUNNER=b1 IP=10.245.152.178 TREE=<ATOM tree> OVR=<override> LABEL=<label> bash notes/tp8dcp8/k2bw/bench_server.sh
# One standalone TP8/DCP8 decode (Mooncake consumer built, no transfers), real-AL GSM8K (GSM8K_N, default 400), then
# AgentX-like prompts (driver/ppbench/agentx_prompts.py: aiperf's coding corpus, 100-140K tokens, AgentX's default
# sampling) prefilled once (pwarm) and the decode-step bench at B = $BS (default 4 8 12 16 20 24). Optional:
#   RAND_BS="16"   the same bench with the old random-id 100K prompts at temperature 0 (the reprofile/rowcap bench)
#   PROF_BS="16"   a 2 s torch-profiler window at these B (needs ATOM_TORCH_PROFILER_DIR in the override)
#   ROUTES=1       the override sets ATOM_K3_MONO_ROUTE_STATS=/logs/route_stats.json: arm it after warm-up and copy
#                  the per-width snapshot after each B (diagnostic only: it adds step time)
#   KEEP_UP=1      leave the server up (and the lock held)
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
for v in RUNNER IP TREE OVR LABEL; do [ -n "${!v}" ] || { echo "bench_server: $v is required"; exit 2; }; done
BS=${BS:-4 8 12 16 20 24}
PROMPTS=${PROMPTS:-$W/runs/k2bw/agentx_prompts.json}
cd $W
out=$(FIRST_ONLY=1 KEEP_CONNECTOR=1 SOLO_PREFILL_IPS=192.0.2.1 SOLO_DECODE_PAD=192.0.2.3 DECODE_ATOM_SRC=$TREE \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 IMAGE_PROFILE=nightly1204 \
  LOCAL_OVERRIDE=$OVR SYNTHETIC_AL=off DECODE="$RUNNER:$IP" CONC=${CONC:-8} GSM8K_N=${GSM8K_N:-400} CLIENT=0 \
  bash $DRV/dp_solo_launch.sh $LABEL)
echo "$out"; RUN_DIR=$(echo "$out" | awk '/^launched/{print $2}')
[ -n "$RUN_DIR" ] || { echo "bench_server: no run dir"; exit 1; }
echo "TREE=$TREE ($(git -C $TREE rev-parse --short HEAD), $(git -C $TREE status --short | wc -l) dirty) OVR=$OVR BS=$BS RAND_BS=${RAND_BS:-} PROF_BS=${PROF_BS:-} ROUTES=${ROUTES:-0}" > $RUN_DIR/BENCH_PARAMS
PORT=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['solo']['port'])")
cat <<CMD | $RUNNER_DIR/q $RUNNER dsa-bench-$(basename $RUN_DIR)
source $VAL/common.sh; source $W/notes/tp8dcp8/dsa/lock190.sh
finish() { [ "${KEEP_UP:-0}" = 1 ] && return; docker rm -f $CPREFIX-decode0 >/dev/null 2>&1; docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG_NIGHTLY -R \$(id -u):\$(id -g) /r; [ "${DROP:-1}" = 1 ] && drop_lock190; }
trap finish EXIT
t0=\$(date +%s)
until grep -qE "CLIENT=0: server left up|FATAL" $RUN_DIR/arm.log 2>/dev/null; do sleep 30; [ \$(( \$(date +%s) - t0 )) -lt 4000 ] || exit 1; done
grep -q FATAL $RUN_DIR/arm.log && exit 1
L=$RUN_DIR/decode0/server.log
B=$DRV/ppbench/prefill_profile_bench.py
DEC_PROMPTS=$PROMPTS DEC_N=24 DEC_CONC=4 python3 \$B localhost:$PORT $RUN_DIR/bench/pwarm pwarm > $RUN_DIR/bench_pwarm.log 2>&1
snap() { [ "${ROUTES:-0}" = 1 ] && cp $RUN_DIR/decode0/route_stats.json $RUN_DIR/bench/routes_\$1.json 2>/dev/null; true; }
[ "${ROUTES:-0}" = 1 ] && touch $RUN_DIR/decode0/route_stats.json.go
for b in $BS; do
  sleep 12; snap pre_agentx_b\$b
  DEC_B=\$b DEC_PROMPTS=$PROMPTS DEC_TEMP=none DEC_PROF=0 DEC_WIN=10 DEC_MAX=\${DEC_MAX:-3000} python3 \$B localhost:$PORT $RUN_DIR/bench/agentx_b\$b decode > $RUN_DIR/bench_agentx_b\$b.log 2>&1 || echo "agentx B=\$b failed" >> $RUN_DIR/arm.log
  sleep 12; snap agentx_b\$b
done
for b in ${PROF_BS:-}; do
  sleep 12
  DEC_B=\$b DEC_PROMPTS=$PROMPTS DEC_TEMP=none DEC_PROF=1 PROF_DELAY=4 PROF_WIN=2 DEC_MAX=\${DEC_MAX:-3000} python3 \$B localhost:$PORT $RUN_DIR/bench/prof_b\$b decode > $RUN_DIR/bench_prof_b\$b.log 2>&1 || echo "prof B=\$b failed" >> $RUN_DIR/arm.log
done
for b in ${RAND_BS:-}; do
  sleep 5; snap pre_rand_b\$b
  DEC_B=\$b DEC_CTX=100000 DEC_PROF=0 DEC_WIN=10 python3 \$B localhost:$PORT $RUN_DIR/bench/rand_b\$b decode > $RUN_DIR/bench_rand_b\$b.log 2>&1 || echo "rand B=\$b failed" >> $RUN_DIR/arm.log
  sleep 12; snap rand_b\$b
done
acc=\$(gsm8k_acc $RUN_DIR)
python3 $W/notes/tp8dcp8/k2bw/bench_table.py $RUN_DIR > $RUN_DIR/bench_table.txt 2>&1 || true
{ grep -ac "Kimi-K3 mono decode on" \$L | sed 's/^/mono on lines: /'
  grep -a "mono decode off\|mono indexer off" \$L | head -3
  grep -a "declined a step" \$L | sed 's/.*declined a step/declined a step/' | sort | uniq -c
  grep -aE "Traceback|gave up" \$L | head -5; } > $RUN_DIR/mono_grep.txt
verdict $RUN_DIR k2bw-bench INFO "gsm8k \${acc:-none}; bench_table.txt"
CMD
echo "queued bench for $RUN_DIR"
