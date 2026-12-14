#!/bin/bash
# hold_e2e.sh <label> <off|on> [what]: take runs/node177.lock (waits), run e2e_longrow.sh, wait for its longmix job to
# finish (decode container removed), release the lock. Env passes through (DUMP, GSM8K_N, AITER_OV, D3_DECODE_SRC).
W=/shared_nfs/rbrugaro/infx_k31_atom; L=$W/runs/node177.lock
until mkdir $L 2>/dev/null; do sleep 20; done
echo "longrow-topk agent (K3.1 decode long-row top-k), $(date -u +%FT%TZ), e2e $1 $2 (standalone decode ~40 min)" > $L/owner
echo "lock taken $(date -u +%T)"
out=$(bash $W/notes/tp8dcp8/longrow/e2e_longrow.sh $1 $2); echo "$out"
RUN=$(echo "$out" | awk '/^launched/{print $2}')
[ -n "$RUN" ] || { rm -f $L/owner; rmdir $L; echo "launch failed, lock released"; exit 1; }
LOG=$W/runner/logs/b1-longmix-$(basename $RUN).log
until grep -q "^EXIT" $LOG 2>/dev/null; do sleep 30; done
sleep 20
echo "done $(date -u +%T)"; tail -3 $RUN/arm.log
rm -f $L/owner; rmdir $L; echo "lock released"
