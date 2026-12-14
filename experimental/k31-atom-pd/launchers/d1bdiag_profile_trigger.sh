#!/bin/bash
# D1: profile windows across the measured hour. Prefill 240:8010 at +10/+30/+50 min (10 s); decode0 190:8020 at +15/+45
# and decode1 168:8020 at +20 (20 s). Each window is start -> sleep -> stop; windows don't overlap.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until R=$(ls -td runs/*_k31-tp8dcp8-c64-d1bdiag-1h 2>/dev/null | head -1) && [ -n "$R" ] && grep -q "Credit phase start: profiling" $R/client.log 2>/dev/null; do sleep 30; done
T0=$(date +%s); echo "$(date -u +%T) measured hour started in $R"
win() { # win <minute> <host:port> <seconds> <label>
  while [ $(( $(date +%s) - T0 )) -lt $(( $1 * 60 )) ]; do sleep 10; done
  echo "$(date -u +%T) $4 start: $(curl -s -m 60 -X POST http://$2/start_profile | head -c 120)"
  sleep $3
  echo "$(date -u +%T) $4 stop: $(curl -s -m 600 -X POST http://$2/stop_profile | head -c 200)"
}
win 10 10.245.151.128:8010 10 prefill0@10
win 15 10.245.154.214:8020 20 decode0@15
win 20 10.245.152.252:8020 20 decode1@20
win 30 10.245.151.128:8010 10 prefill0@30
win 45 10.245.154.214:8020 20 decode0@45
win 50 10.245.151.128:8010 10 prefill0@50
echo "$(date -u +%T) all windows done"
