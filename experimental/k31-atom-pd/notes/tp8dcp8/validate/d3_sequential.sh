#!/bin/bash
# d3_sequential.sh: D3 mono then off on one runner, waiting for each arm (dp_solo_launch.sh only queues).
# From the login node, detached: RUNNER=<role> IP=<ip> [D3_OVR_MONO=..] [D3_OVR_OFF=..] bash d3_sequential.sh
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until grep -q "^EXIT" runner/logs/$RUNNER-verify-*.log 2>/dev/null && grep -q "^EXIT" runner/logs/$RUNNER-pull-nightly.log 2>/dev/null; do sleep 20; done
grep -q "final 0 bad" runner/logs/$RUNNER-verify-*.log || { echo "shard verify failed"; exit 3; }
for arm in mono off; do
  while ls runner/queue-$RUNNER/ | grep -q "\.running$"; do sleep 30; done
  echo "$(date -u +%T) start $arm"
  ARM=$arm bash notes/tp8dcp8/validate/d3_mono_solo_decode.sh
  sleep 30
  while ls runner/queue-$RUNNER/ | grep -qE "\.(sh|running)$"; do sleep 30; done
  R=$(ls -td runs/*d3* runs/*mono-solo* 2>/dev/null | head -1)
  echo "$(date -u +%T) done $arm: $R $(tail -3 $R/VERDICT 2>/dev/null)"
  bash driver/stop.sh $R >/dev/null 2>&1; sleep 60
done
