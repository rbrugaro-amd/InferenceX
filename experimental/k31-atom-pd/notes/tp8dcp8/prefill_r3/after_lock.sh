#!/bin/bash
# after_lock.sh: wait until runs/PD_OVERHEAD_LOCK is gone and s0 is idle, then unit_tests.sh, then (if every VERDICT
# line is PASS) ab.sh base r3 r3_prof. Gives up at DEADLINE (UTC epoch seconds) while the lock is still there.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
DEADLINE=${DEADLINE:-$(date -u -d "today 13:30" +%s)}
while [ -e runs/PD_OVERHEAD_LOCK ] || ls runner/queue-s0/ | grep -q "\.\(running\|sh\)$"; do
  [ $(date -u +%s) -lt $DEADLINE ] || { echo "$(date -u +%T) gave up: lock still there"; exit 3; }
  sleep 60
done
echo "$(date -u +%T) lock gone, s0 idle: unit tests"
runner/q s0 r3-unit < notes/tp8dcp8/prefill_r3/unit_tests.sh
sleep 30
while ls runner/queue-s0/ | grep -q "r3-unit\.\(running\|sh\)$"; do sleep 20; done
d=$(ls -td runs/*_prefill-r3-unit | head -1); cat $d/VERDICT
grep -q FAIL $d/VERDICT && { echo "$(date -u +%T) unit tests failed: no A/B"; exit 1; }
RUNNER=s0 IP=10.245.148.78 bash notes/tp8dcp8/prefill_r3/ab.sh base r3 r3_prof
echo "$(date -u +%T) all done"
