#!/bin/bash
# bench.sh <run_dir>: queued on the prefill runner after a PERF_CLIENT=0 launch (driver/launch_tp8dcp8.sh). Waits for arm.sh
# to leave the servers up, then drives the P/D finishing-step load through the router (pdfinish_load.py phases warm, short,
# mid, long; PHASES overrides) with py-spy dumps of the prefill's EngineCore/TP0 during `short` and a 30 s py-spy record
# during `long` (PYSPY=0 skips them). Results: <run_dir>/bench/<phase>.json, <run_dir>/prefill0/pyspy/. Leaves the servers
# up; driver/stop.sh stops them.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
RUN=$1; D=$W/driver/pdfinish; B=$RUN/bench; mkdir -p $B
say() { echo "$(date -u +%T) bench: $*" | tee -a $RUN/arm.log; }
t0=$(date +%s)
until grep -qE "CLIENT=0: servers left up|FATAL" $RUN/arm.log 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 5400 ] && { say "timeout waiting for arm"; exit 2; }; sleep 20; done
grep -q FATAL $RUN/arm.log && { say "arm FATAL, no bench"; exit 3; }
export SERVED_MODEL_NAME=$(python3 -c "import json;print(json.load(open('$RUN/plan.json'))['served_model_name'])")
for ph in ${PHASES:-warm short mid long}; do
  say "phase $ph start"
  if [ "${PYSPY:-1}" = 1 ]; then
    case $ph in
      short) (sleep 60; bash $D/pyspy.sh $CPREFIX-prefill0 $RUN/prefill0/pyspy dump 40 > $B/pyspy_$ph.log 2>&1) & ;;
      long) (sleep 120; bash $D/pyspy.sh $CPREFIX-prefill0 $RUN/prefill0/pyspy record 30 > $B/pyspy_$ph.log 2>&1) & ;;
    esac
  fi
  python3 $D/pdfinish_load.py localhost:$ROUTER_PORT $B $ph > $B/$ph.log 2>&1
  say "phase $ph: $(tail -1 $B/$ph.log | cut -c1-300)"
  wait
done
say "bench done"
