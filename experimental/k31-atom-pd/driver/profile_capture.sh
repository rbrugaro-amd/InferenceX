#!/bin/bash
# profile_capture.sh <run_dir> [delay_s] [window_s]: from any node. Waits for the AgentX profiling phase, then after
# delay_s POSTs /start_profile to every prefill and the decode front (servers started with ATOM_TORCH_PROFILER_DIR),
# waits window_s, POSTs /stop_profile. Traces land in each node's <run_dir>/<node>/torch_prof/.
RUN_DIR=$1; DELAY=${2:-420}; WIN=${3:-12}
say() { echo "$(date -u +%T) profile: $*" | tee -a $RUN_DIR/arm.log; }
until grep -q "Phase profiling (profiling) started" $RUN_DIR/client.log 2>/dev/null; do grep -q "client exit" $RUN_DIR/arm.log 2>/dev/null && exit 1; sleep 15; done
sleep $DELAY
EPS=$(python3 -c "
import json;p=json.load(open('$RUN_DIR/plan.json'))
for n in p['nodes']:
    a=n['argv']
    if n['role']=='prefill' or n['name']=='decode0': print(f\"{n['ip']}:{a[a.index('--server-port')+1]}\")")
for e in $EPS; do say "start $e: $(curl -s -m 60 -X POST http://$e/start_profile | head -c 120)"; done
sleep $WIN
for e in $EPS; do say "stop $e: $(curl -s -m 600 -X POST http://$e/stop_profile | head -c 300)"; done
