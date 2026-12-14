#!/bin/bash
# Waits for burst node 157 (b0) to be verified + prepped and for s0/s1 to be idle, then launches the 3-node R2 run.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until grep -q "^EXIT" runner/logs/b0-verify-157.log 2>/dev/null && grep -q "^EXIT" runner/logs/b0-pull-nightly.log 2>/dev/null; do sleep 20; done
grep -q "final 0 bad" runner/logs/b0-verify-157.log || { echo "$(date -u +%T) b0 shard verify FAILED"; exit 3; }
grep -q "prep_node: OK" runner/logs/b0-pull-nightly.log || { echo "$(date -u +%T) b0 prep FAILED"; exit 3; }
echo "$(date -u +%T) b0 ready"
while ls runner/queue-s0/ runner/queue-s1/ | grep -qE "\.(sh|running)$"; do sleep 30; done
echo "$(date -u +%T) s0/s1 idle; launching R2"
R2=1 OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r2-int8rowtail-stepprof.yaml ROWTAIL_AITER=1 \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-step-prof DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2b \
  PREFILL="b0:10.245.154.182" DECODE="s0:10.245.148.78 s1:10.245.156.25" RUN_LABEL=k31-tp8dcp8-c64-r2 \
  bash driver/launch_tp8dcp8.sh
