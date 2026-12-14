#!/bin/bash
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until grep -q "^EXIT" runner/logs/b0-prep-236.log 2>/dev/null; do sleep 20; done
grep -q PREP_ALL_OK runner/logs/b0-prep-236.log || { echo "$(date -u +%T) 236 prep FAILED"; exit 3; }
echo "$(date -u +%T) 236 ready"
while ls runner/queue-s0/ runner/queue-s1/ | grep -qE "\.(sh|running)$"; do sleep 30; done
sleep 120
while ls runner/queue-s0/ runner/queue-s1/ | grep -qE "\.(sh|running)$"; do sleep 30; done
echo "$(date -u +%T) s0/s1 idle; launching R4"
PREFILL="b0:10.245.151.168" DECODE="s0:10.245.148.78 s1:10.245.158.53" R2=1 ROWTAIL_AITER=1 \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2b \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r5.yaml RUN_LABEL=k31-tp8dcp8-c64-r5 bash driver/launch_tp8dcp8.sh
