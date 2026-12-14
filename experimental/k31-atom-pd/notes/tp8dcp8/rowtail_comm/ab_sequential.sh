#!/bin/bash
# ab_sequential.sh: run ab_arms.sh one arm at a time (solo_prefill.sh only queues; the runner starts queued scripts in
# parallel). From the login node, detached: RUNNER=<role> IP=<ip> [QR_SO=...] bash ab_sequential.sh arm1 arm2 ...
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
for arm in "$@"; do
  # wait until nothing else runs on the runner (prep_node refuses foreign containers)
  while ls runner/queue-$RUNNER/ | grep -q "\.running$"; do sleep 30; done
  echo "$(date -u +%T) start $arm"
  bash notes/tp8dcp8/rowtail_comm/ab_arms.sh $arm || { echo "arm $arm failed to queue"; continue; }
  sleep 20
  until ! ls runner/queue-$RUNNER/ | grep -q "solo-prefill-.*k31-tp8-rowtail-$arm.*\.\(sh\|running\)$"; do sleep 30; done
  echo "$(date -u +%T) done $arm: $(cat $(ls -td runs/*_k31-tp8-rowtail-$arm | head -1)/VERDICT 2>/dev/null | tail -2)"
  sleep 30
done
