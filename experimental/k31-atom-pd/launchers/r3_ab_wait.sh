#!/bin/bash
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
while [ -e runs/PD_OVERHEAD_LOCK ] || ls runner/queue-s0/ | grep -qE "\.(sh|running)$"; do sleep 30; done
sleep 60
while [ -e runs/PD_OVERHEAD_LOCK ] || ls runner/queue-s0/ | grep -qE "\.(sh|running)$"; do sleep 30; done
echo "$(date -u +%T) s0 free; starting r3 A/B"
RUNNER=s0 IP=10.245.148.78 bash notes/tp8dcp8/prefill_r3/ab.sh base r3 r3_prof
echo "$(date -u +%T) ab.sh returned"
