#!/bin/bash
# profile_window.sh <run_dir> <node> <port> <minutes after client start> <seconds>: one torch-profiler window on a server.
set -eo pipefail
source "$SITE_ENV"
RUN_DIR=$1; NODE=$2; PORT=$3; AFTER_MIN=$4; SECS=$5
IP=$(python3 -c "import json;print([n['ip'] for n in json.load(open('$RUN_DIR/plan.json'))['nodes'] if n['name']=='$NODE'][0])")
until grep -q "arm: client:" $RUN_DIR/arm.log 2>/dev/null; do sleep 20; done
sleep $((AFTER_MIN * 60))
echo "$(date -u +%T) start_profile $NODE"; curl -s -m 60 -X POST http://$IP:$PORT/start_profile; echo
sleep $SECS
echo "$(date -u +%T) stop_profile $NODE"; curl -s -m 1800 -X POST http://$IP:$PORT/stop_profile; echo
echo "$(date -u +%T) done"
